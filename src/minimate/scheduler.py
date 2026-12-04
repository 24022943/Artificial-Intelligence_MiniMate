"""Durable background scanner. Audio is queued back to the application's single worker."""
from datetime import timedelta
from pathlib import Path
from queue import Queue, Empty
from threading import Thread, Event
from uuid import uuid4
from .recurrence import local, stamp
from .storage import SQLiteStore

class ReminderScheduler:
    def __init__(self,database,on_notification,on_error=None,*,clock=local,grace_seconds=120,interval=.25,live_since=None):
        self.database=str(database);self.on_notification=on_notification
        self.on_error=on_error or (lambda error:None)
        self.clock,self.grace_seconds,self.interval=clock,grace_seconds,interval
        self.stop_event=Event();self.acks=Queue();self.store=None
        self.live_since=local(live_since or clock())
        self.owner=uuid4().hex;self.owns_lease=False

    def _lease(self,now):
        connection=self.store.connection
        connection.execute('CREATE TABLE IF NOT EXISTS scheduler_lease(name TEXT PRIMARY KEY,owner TEXT NOT NULL,expires TEXT NOT NULL)')
        with connection:
            cursor=connection.execute("INSERT INTO scheduler_lease VALUES('reminders',?,?) ON CONFLICT(name) DO UPDATE SET owner=excluded.owner,expires=excluded.expires WHERE scheduler_lease.owner=excluded.owner OR scheduler_lease.expires<=?",
                (self.owner,stamp(now+timedelta(seconds=10)),stamp(now)))
        if cursor.rowcount and not self.owns_lease:
            self.store.recover_occurrences()
            self.store.recover_session_events(self.live_since)
        self.owns_lease=bool(cursor.rowcount)
        return self.owns_lease

    def step(self,now=None):
        """Deterministic entry point; tests call this with a frozen clock."""
        now=local(now or self.clock())
        if not self._lease(now):return []
        while True:
            try:identity,status,error,kind=self.acks.get_nowait()
            except Empty:break
            (self.store.finish_session_event if kind=='session_completed' else self.store.finish_occurrence)(identity,status,error)
        completion=self.store.complete_due_session(now,self.live_since)
        events=self.store.claim_due_reminders(now,self.grace_seconds)+self.store.claim_session_events()
        if completion and completion['status']=='suppressed':events.append(dict(completion,id=completion['event_id']))
        for event in events:
            try:self.on_notification(event)
            except Exception as error:
                (self.store.finish_session_event if event.get('kind')=='session_completed' else self.store.finish_occurrence)(event['id'],'failed',str(error))
                self.on_error(str(error))
        return events

    def acknowledge(self,identity,audio_status,error=None,kind='reminder'):
        self.acks.put((identity,audio_status,error,kind))

    def start(self):
        if self.database==':memory:':return
        self.thread=Thread(target=self.run,name='minimate-reminder-scanner',daemon=False)
        self.thread.start()

    def run(self):
        try:
            self.store=SQLiteStore(self.database)
            while not self.stop_event.is_set():
                try:self.step()
                except Exception as error:self.on_error(str(error))
                self.stop_event.wait(self.interval)
        except Exception as error:self.on_error(str(error))
        finally:
            if self.store:
                try:
                    while True:
                        try:identity,status,error,kind=self.acks.get_nowait()
                        except Empty:break
                        (self.store.finish_session_event if kind=='session_completed' else self.store.finish_occurrence)(identity,status,error)
                    if self.owns_lease:
                        with self.store.connection:
                            self.store.connection.execute("DELETE FROM scheduler_lease WHERE owner=?",(self.owner,))
                finally:self.store.close()

    def stop(self):
        self.stop_event.set()
        if getattr(self,'thread',None):self.thread.join()

def notification_text(event):
    return event['content'] if event.get('kind')=='session_completed' else f"Đã đến giờ {event['content']}."

def speak_notification(pipeline,event,scheduler,muted=False,on_state=None):
    """Call only on the pipeline owner thread. Never re-enter TaskManager."""
    session_event=event.get('kind')=='session_completed'
    valid=pipeline.manager.store.session_event_pending if session_event else pipeline.manager.store.occurrence_pending
    if not valid(event['id']):return
    try:
        if on_state:on_state('speaking' if not muted else 'idle')
        if not muted:
            if session_event:pipeline.tts.chime()
            pipeline.tts.speak(notification_text(event),pipeline.work_dir/('alarm_'+str(event['id'])+'.wav'))
        scheduler.acknowledge(event['id'],'muted' if muted else 'spoken',kind='session_completed' if session_event else 'reminder')
    except Exception as error:
        scheduler.acknowledge(event['id'],'failed',str(error),kind='session_completed' if session_event else 'reminder')
        if on_state:on_state('error')
        return str(error)
    finally:
        if on_state:on_state('idle')
