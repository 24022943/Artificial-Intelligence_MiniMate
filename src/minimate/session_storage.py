"""Durable session timing and once-only completion events, independent of audio work."""
from datetime import timedelta
from pathlib import Path
from uuid import uuid4
import json
from .recurrence import local,stamp

def session_deadline(row):
    base=row.get('resumed_at') or row.get('started_at')
    if not base or row.get('duration_minutes') is None:return None
    budget=row.get('remaining_seconds')
    if budget is None:budget=row['duration_minutes']*60
    return local(base)+timedelta(seconds=budget)

class SessionStorage:
    def migrate_sessions(self):
        columns={r['name'] for r in self.connection.execute('PRAGMA table_info(sessions)')}
        for name,kind in {'remaining_seconds':'REAL','resumed_at':'TEXT','session_id':'TEXT','version':'INTEGER NOT NULL DEFAULT 0'}.items():
            if name not in columns:self.connection.execute(f'ALTER TABLE sessions ADD COLUMN {name} {kind}')
        self.connection.execute('''CREATE TABLE IF NOT EXISTS session_events(
            event_id TEXT PRIMARY KEY, session_id TEXT NOT NULL UNIQUE, kind TEXT NOT NULL,
            content TEXT NOT NULL, scheduled_at TEXT NOT NULL, created_at TEXT NOT NULL,
            status TEXT NOT NULL, audio_status TEXT NOT NULL, error TEXT, delivered_at TEXT)''')
        self.connection.execute('UPDATE sessions SET session_id=? WHERE session_id IS NULL',(uuid4().hex,))
        self.connection.commit()

    def write_session(self,state,duration_minutes,started_at,updated_at,remaining_seconds=None,resumed_at=None,session_id=None,expected_version=None):
        values=(state,duration_minutes,started_at.isoformat() if started_at else None,updated_at.isoformat(),remaining_seconds,
                resumed_at.isoformat() if resumed_at else None,session_id or uuid4().hex)
        with self.connection:
            if expected_version==-1:
                cursor=self.connection.execute('''INSERT OR IGNORE INTO sessions(id,state,duration_minutes,started_at,updated_at,remaining_seconds,resumed_at,session_id,version)
                    VALUES(1,?,?,?,?,?,?,?,0)''',values)
            elif expected_version is not None:
                cursor=self.connection.execute('''UPDATE sessions SET state=?,duration_minutes=?,started_at=?,updated_at=?,remaining_seconds=?,resumed_at=?,session_id=?,version=version+1
                    WHERE id=1 AND version=?''',(*values,expected_version))
            else:
                cursor=self.connection.execute('''INSERT INTO sessions(id,state,duration_minutes,started_at,updated_at,remaining_seconds,resumed_at,session_id,version)
                VALUES(1,?,?,?,?,?,?,?,0) ON CONFLICT(id) DO UPDATE SET state=excluded.state,
                duration_minutes=excluded.duration_minutes,started_at=excluded.started_at,updated_at=excluded.updated_at,
                remaining_seconds=excluded.remaining_seconds,resumed_at=excluded.resumed_at,session_id=excluded.session_id,
                version=sessions.version+1''',values)
            if not cursor.rowcount:return None
            return self.connection.execute('SELECT version FROM sessions WHERE id=1').fetchone()[0]

    def complete_due_session(self,now,live_since):
        now=local(now);event=None
        self.connection.execute('BEGIN IMMEDIATE')
        try:
            saved=self.connection.execute("SELECT * FROM sessions WHERE id=1 AND state='active'").fetchone()
            if saved:
                row=dict(saved);due=session_deadline(row)
                if due and due<=now:
                    audible=due>local(live_since)
                    self.connection.execute("UPDATE sessions SET state='completed',remaining_seconds=0,version=version+1,updated_at=? WHERE id=1 AND version=?",(stamp(now),row['version']))
                    text=f"Phiên học {row['duration_minutes']} phút đã kết thúc. Bạn nên nghỉ ngơi một chút nhé."
                    event=dict(event_id=row['session_id']+'.completed',session_id=row['session_id'],kind='session_completed',content=text,
                        scheduled_at=stamp(due),created_at=stamp(now),status='pending' if audible else 'suppressed',
                        audio_status='new' if audible else 'suppressed',error=None,delivered_at=None)
                    names=list(event)
                    cursor=self.connection.execute('INSERT OR IGNORE INTO session_events('+','.join(names)+') VALUES('+','.join('?' for _ in names)+')',list(event.values()))
                    if not cursor.rowcount:event=None
            self.connection.commit()
        except Exception:
            self.connection.rollback();raise
        if event:self.log_session_event(event)
        return event

    def claim_session_events(self):
        with self.connection:
            rows=self.connection.execute("SELECT * FROM session_events WHERE status='pending' AND audio_status='new' ORDER BY created_at").fetchall()
            for row in rows:self.connection.execute("UPDATE session_events SET audio_status='queued' WHERE event_id=?",(row['event_id'],))
        return [dict(r,id=r['event_id'],audio_status='queued') for r in rows]

    def session_event_pending(self,identity):
        return self.connection.execute("SELECT 1 FROM session_events WHERE event_id=? AND status='pending'",(identity,)).fetchone() is not None

    def finish_session_event(self,identity,audio_status,error=None):
        with self.connection:
            cursor=self.connection.execute("UPDATE session_events SET status=?,audio_status=?,error=?,delivered_at=? WHERE event_id=? AND status='pending'",
                ('failed' if error else 'delivered',audio_status,error,stamp(local()),identity))
        if cursor.rowcount:self.log_session_event(dict(self.connection.execute('SELECT * FROM session_events WHERE event_id=?',(identity,)).fetchone()))

    def recover_session_events(self,cutoff):
        rows=self.connection.execute("SELECT * FROM session_events WHERE status='pending' AND created_at<?",(stamp(cutoff),)).fetchall()
        with self.connection:self.connection.execute("UPDATE session_events SET status='interrupted',audio_status='interrupted',error='Ứng dụng đã dừng; không tự phát lại thông báo kết thúc phiên.' WHERE status='pending' AND created_at<?",(stamp(cutoff),))
        for row in rows:self.log_session_event(dict(row,status='interrupted',audio_status='interrupted'))

    def recent_session_events(self,limit=20):
        return [dict(r,id=r['event_id']) for r in self.connection.execute('SELECT * FROM session_events ORDER BY created_at DESC LIMIT ?',(limit,))]

    def log_session_event(self,event):
        if self.database_path==':memory:':return
        database=Path(self.database_path).resolve()
        root=database.parent.parent if database.parent.name=='data' else database.parent
        try:
            path=root/'logs'/'session_events.jsonl';path.parent.mkdir(parents=True,exist_ok=True)
            with path.open('a',encoding='utf-8') as handle:handle.write(json.dumps(event,ensure_ascii=False)+'\n')
        except OSError as error:
            self.session_log_errors=getattr(self,'session_log_errors',[])+[str(error)]
