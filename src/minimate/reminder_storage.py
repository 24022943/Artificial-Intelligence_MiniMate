"""Calendar storage and atomic occurrence claims; connections stay on their owner thread."""
from datetime import datetime, timedelta
import json
from functools import wraps
from time import perf_counter
from .recurrence import local, stamp, next_occurrence, occurrences, recurrence_label
from .text_norm import clean_text

def measured(method):
    @wraps(method)
    def wrapped(self,*args,**kwargs):
        before=self.persistence_ms;started=perf_counter()
        try:return method(self,*args,**kwargs)
        finally:self.persistence_ms=before+(perf_counter()-started)*1000
    return wrapped

class ReminderStorage:
    def migrate_reminders(self):
        columns={r['name'] for r in self.connection.execute('PRAGMA table_info(reminders)')}
        for name,kind in {'repeat_rule':'TEXT','timezone':"TEXT NOT NULL DEFAULT 'Asia/Ho_Chi_Minh'",'next_due_at':'TEXT','version':'INTEGER NOT NULL DEFAULT 0'}.items():
            if name not in columns:self.connection.execute(f'ALTER TABLE reminders ADD COLUMN {name} {kind}')
        self.connection.executescript('''
            CREATE TABLE IF NOT EXISTS reminder_context (name TEXT PRIMARY KEY, reminder_id INTEGER NOT NULL);
            CREATE TABLE IF NOT EXISTS reminder_occurrences (
              id INTEGER PRIMARY KEY AUTOINCREMENT, reminder_id INTEGER NOT NULL, scheduled_at TEXT NOT NULL,
              content TEXT NOT NULL, status TEXT NOT NULL, audio_status TEXT NOT NULL DEFAULT 'queued',
              error TEXT, created_at TEXT NOT NULL, delivered_at TEXT,
              UNIQUE(reminder_id, scheduled_at));
            CREATE TABLE IF NOT EXISTS reminder_skips (
              reminder_id INTEGER NOT NULL, scheduled_at TEXT NOT NULL, PRIMARY KEY(reminder_id,scheduled_at));
            CREATE INDEX IF NOT EXISTS reminders_due ON reminders(status,next_due_at);
        ''')
        for row in self.connection.execute("SELECT id,reminder_at FROM reminders WHERE next_due_at IS NULL AND status='scheduled'").fetchall():
            self.connection.execute('UPDATE reminders SET next_due_at=? WHERE id=?',(stamp(row['reminder_at']),row['id']))
        self.connection.commit()

    def add_reminder(self,content,reminder_at,created_at,repeat_rule=None):
        identity, _ = self.save_reminder(content, reminder_at, created_at, repeat_rule)
        return identity

    @measured
    def save_reminder(self, content, reminder_at, created_at, repeat_rule=None):
        """Return (id, changed), comparing the local date and minute shown to the user."""
        minute = local(reminder_at).replace(second=0, microsecond=0)
        end = minute + timedelta(minutes=1)
        key = clean_text(content).casefold()
        rule_json = json.dumps(repeat_rule) if repeat_rule else None
        rule = json.loads(rule_json) if rule_json else None
        with self.connection:
            # Serialize the check and write across the CLI, monitor and scheduler.
            self.connection.execute('BEGIN IMMEDIATE')
            candidates = self.connection.execute(
                """SELECT id, content, repeat_rule, reminder_at FROM reminders
                   WHERE status='scheduled' AND
                   ((next_due_at >= ? AND next_due_at < ?) OR repeat_rule IS NOT NULL)""",
                (stamp(minute), stamp(end)))
            single_id = None
            for row in candidates:
                if clean_text(row['content']).casefold() != key:
                    continue
                saved_rule = json.loads(row['repeat_rule']) if row['repeat_rule'] else None
                if rule and saved_rule and rule != saved_rule:
                    continue
                occurrence = next(occurrences(saved_rule, row['reminder_at'], minute, end), None)
                if occurrence is None:
                    continue
                if saved_rule and self.connection.execute(
                    'SELECT 1 FROM reminder_skips WHERE reminder_id=? AND scheduled_at=?',
                    (row['id'], stamp(occurrence))).fetchone():
                    continue
                if rule and not saved_rule:
                    single_id = row['id']
                    continue
                self.connection.execute("INSERT OR REPLACE INTO reminder_context VALUES('mentioned',?)", (row['id'],))
                return row['id'], False
            if single_id is not None:
                identity = single_id
                self.connection.execute(
                    'UPDATE reminders SET repeat_rule=?, reminder_at=?, next_due_at=?, version=version+1 WHERE id=?',
                    (rule_json, reminder_at.isoformat(), stamp(reminder_at), identity))
            else:
                cursor=self.connection.execute('INSERT INTO reminders(content,reminder_at,created_at,repeat_rule,next_due_at) VALUES(?,?,?,?,?)',
                    (content,reminder_at.isoformat(),created_at.isoformat(),rule_json,stamp(reminder_at)))
                identity=cursor.lastrowid
            self.connection.execute("INSERT INTO reminder_context VALUES('created',?) ON CONFLICT(name) DO UPDATE SET reminder_id=excluded.reminder_id",(identity,))
            self.connection.execute("INSERT INTO reminder_context VALUES('mentioned',?) ON CONFLICT(name) DO UPDATE SET reminder_id=excluded.reminder_id",(identity,))
        return identity, True

    @measured
    def referenced_reminder(self,kind):
        row=self.connection.execute('SELECT r.* FROM reminders r JOIN reminder_context c ON r.id=c.reminder_id WHERE c.name=? AND r.status IN (?,?)',
            (kind,'scheduled','completed')).fetchone()
        return dict(row) if row else None

    @measured
    def remember_reminder(self,identity):
        with self.connection:
            self.connection.execute("INSERT INTO reminder_context VALUES('mentioned',?) ON CONFLICT(name) DO UPDATE SET reminder_id=excluded.reminder_id",(identity,))

    @measured
    def clear_reminder_reference(self,kind):
        with self.connection:self.connection.execute('DELETE FROM reminder_context WHERE name=?',(kind,))

    @measured
    def query_reminders(self,start,end):
        start,end=local(start),local(end)
        if end<=start or end-start>timedelta(days=366):raise ValueError('Khoảng tra cứu tối đa 366 ngày.')
        result=[]
        for saved in self.connection.execute("SELECT * FROM reminders WHERE status IN ('scheduled','completed')").fetchall():
            row=dict(saved);rule=json.loads(row['repeat_rule']) if row['repeat_rule'] else None
            for due in occurrences(rule,row['reminder_at'],start,end):
                key=stamp(due)
                if self.connection.execute('SELECT 1 FROM reminder_skips WHERE reminder_id=? AND scheduled_at=?',(row['id'],key)).fetchone():continue
                event=self.connection.execute('SELECT status FROM reminder_occurrences WHERE reminder_id=? AND scheduled_at=?',(row['id'],key)).fetchone()
                result.append(dict(row,reminder_at=due.isoformat(),series_reminder_at=row['reminder_at'],
                    occurrence_status=event['status'] if event else ('overdue' if due<local() else 'scheduled'),repeat_label=recurrence_label(rule)))
                if len(result)>500:raise ValueError('Khoảng tra cứu có quá nhiều lần nhắc. Hãy chọn khoảng ngắn hơn.')
        return sorted(result,key=lambda r:(local(r['reminder_at']),r['id']))

    def upcoming_reminders(self,now=None):
        now=local(now)
        rows=self.connection.execute("SELECT * FROM reminders WHERE status='scheduled' AND next_due_at>=? ORDER BY next_due_at,id",(stamp(now),)).fetchall()
        return [dict(r,reminder_at=local(r['next_due_at']).isoformat() if r['repeat_rule'] else r['reminder_at'],repeat_label=recurrence_label(json.loads(r['repeat_rule'])) if r['repeat_rule'] else '') for r in rows]

    def find_reminders(self,content=None,day=None,clock=None):
        from .intent_baseline import normalize
        if day:
            start=local(datetime.combine(day,datetime.min.time()))
            rows=self.query_reminders(start,start+timedelta(days=1))
        else:rows=[dict(r) for r in self.connection.execute("SELECT * FROM reminders WHERE status='scheduled' ORDER BY next_due_at,id")]
        result=[]
        for r in rows:
            due=local(r['reminder_at'])
            if content and normalize(content) not in normalize(r['content']):continue
            if clock and (due.hour,due.minute)!=clock:continue
            # Snapshots compare the stable series anchor, not an expanded calendar date.
            selected=dict(r)
            selected['occurrence_at']=r['reminder_at'] if day else r.get('next_due_at')
            selected['reminder_at']=r.get('series_reminder_at',r['reminder_at'])
            result.append(selected)
        return result

    def delete_reminder(self,snapshot,scope='series'):
        with self.connection:
            row=self.connection.execute('SELECT * FROM reminders WHERE id=?',(snapshot['id'],)).fetchone()
            if not row or row['status']=='cancelled' or any(row[k]!=snapshot[k] for k in ('content','reminder_at','version')):return False
            if scope=='occurrence':
                if not row['repeat_rule'] or not snapshot.get('occurrence_at'):return False
                due=local(snapshot['occurrence_at']);key=stamp(due)
                if self.connection.execute('SELECT 1 FROM reminder_occurrences WHERE reminder_id=? AND scheduled_at=?',(row['id'],key)).fetchone():return False
                self.connection.execute('INSERT OR IGNORE INTO reminder_skips VALUES(?,?)',(row['id'],key))
                if key==row['next_due_at']:
                    following=next_occurrence(json.loads(row['repeat_rule']),due)
                    self.connection.execute('UPDATE reminders SET next_due_at=?,version=version+1 WHERE id=?',(stamp(following),row['id']))
                else:self.connection.execute('UPDATE reminders SET version=version+1 WHERE id=?',(row['id'],))
            else:
                self.connection.execute("UPDATE reminders SET status='cancelled',version=version+1 WHERE id=?",(row['id'],))
                self.connection.execute("UPDATE reminder_occurrences SET status='cancelled',audio_status='cancelled' WHERE reminder_id=? AND status='pending'",(row['id'],))
        return True

    def claim_due_reminders(self,now,grace_seconds=120):
        now=local(now);claimed=[]
        self.connection.execute('BEGIN IMMEDIATE')
        try:
            for saved in self.connection.execute("SELECT * FROM reminders WHERE status='scheduled' AND next_due_at<=? ORDER BY next_due_at,id",(stamp(now),)).fetchall():
                r=dict(saved);due=local(r['next_due_at']);rule=json.loads(r['repeat_rule']) if r['repeat_rule'] else None
                skipped=self.connection.execute('SELECT 1 FROM reminder_skips WHERE reminder_id=? AND scheduled_at=?',(r['id'],stamp(due))).fetchone()
                missed=(now-due).total_seconds()>grace_seconds
                state='skipped' if skipped else 'missed' if missed else 'pending'
                cursor=self.connection.execute('INSERT OR IGNORE INTO reminder_occurrences(reminder_id,scheduled_at,content,status,audio_status,created_at) VALUES(?,?,?,?,?,?)',
                    (r['id'],stamp(due),r['content'],state,'queued' if state=='pending' else state,stamp(now)))
                if cursor.rowcount:
                    claimed.append(dict(self.connection.execute('SELECT * FROM reminder_occurrences WHERE id=?',(cursor.lastrowid,)).fetchone()))
                if rule:
                    following=next_occurrence(rule,now)
                    while self.connection.execute('SELECT 1 FROM reminder_skips WHERE reminder_id=? AND scheduled_at=?',(r['id'],stamp(following))).fetchone():following=next_occurrence(rule,following)
                    self.connection.execute('UPDATE reminders SET next_due_at=? WHERE id=?',(stamp(following),r['id']))
                else:self.connection.execute("UPDATE reminders SET status='completed',next_due_at=NULL WHERE id=?",(r['id'],))
            self.connection.commit()
        except Exception:
            self.connection.rollback();raise
        return claimed

    def finish_occurrence(self,identity,audio_status,error=None):
        with self.connection:
            self.connection.execute("UPDATE reminder_occurrences SET status=?,audio_status=?,error=?,delivered_at=? WHERE id=? AND status='pending'",
                ('failed' if error else 'delivered',audio_status,error,stamp(local()),identity))

    def occurrence_pending(self,identity):
        return self.connection.execute("SELECT 1 FROM reminder_occurrences o JOIN reminders r ON r.id=o.reminder_id WHERE o.id=? AND o.status='pending' AND r.status!='cancelled'",(identity,)).fetchone() is not None

    def recent_notifications(self,limit=30):
        return [dict(r) for r in self.connection.execute("SELECT * FROM reminder_occurrences WHERE status!='skipped' ORDER BY id DESC LIMIT ?",(limit,))]

    def recover_occurrences(self):
        with self.connection:
            self.connection.execute("UPDATE reminder_occurrences SET status='interrupted',audio_status='interrupted',error='Ứng dụng đã dừng trước khi xác nhận phát xong.' WHERE status='pending'")
