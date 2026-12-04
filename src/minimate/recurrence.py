"""Vietnam-local calendar rules; persisted scheduler instants are UTC."""
from datetime import datetime, timedelta, timezone, time, date
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

try:VIETNAM = ZoneInfo('Asia/Ho_Chi_Minh')
except ZoneInfoNotFoundError:
    # Windows' bare Python may lack tzdata; Vietnam's supported calendar uses UTC+7.
    VIETNAM = timezone(timedelta(hours=7),'Asia/Ho_Chi_Minh')

def local(value=None):
    value = value or datetime.now(VIETNAM)
    if isinstance(value,str): value=datetime.fromisoformat(value)
    return value.replace(tzinfo=VIETNAM) if value.tzinfo is None else value.astimezone(VIETNAM)

def stamp(value):
    return local(value).astimezone(timezone.utc).isoformat()

def next_occurrence(rule, after, first=None):
    after=local(after)
    floor=local(first) if first else None
    day=max(after.date(),floor.date()) if floor else after.date()
    for offset in range(8):
        candidate=datetime.combine(day+timedelta(days=offset),time(rule['hour'],rule['minute']),VIETNAM)
        if rule['frequency']=='weekly' and candidate.weekday() not in rule['weekdays']:continue
        if candidate>after and (floor is None or candidate>=floor):return candidate
    raise ValueError('Không tìm thấy lần lặp tiếp theo trong quy tắc lịch.')

def occurrences(rule, first, start, end):
    first,start,end=local(first),local(start),local(end)
    if not rule:
        if start<=first<end:yield first
        return
    cursor=next_occurrence(rule,start-timedelta(microseconds=1),first)
    while cursor<end:
        yield cursor
        cursor=next_occurrence(rule,cursor,first)

def recurrence_label(rule):
    if not rule:return ''
    if rule['frequency']=='daily':return 'mỗi ngày'
    labels=['thứ hai','thứ ba','thứ tư','thứ năm','thứ sáu','thứ bảy','chủ nhật']
    return ', '.join(labels[d] for d in rule['weekdays'])+' hàng tuần'
