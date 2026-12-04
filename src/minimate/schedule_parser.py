"""Calendar extensions layered on the existing single-reminder slot parser."""
from dataclasses import dataclass
from datetime import datetime, timedelta
import re
from .recurrence import local
from .text_norm import normalize_time, NUMBER, NUMBER_WORD, _number

WEEKDAY=r'(?:thứ\s*[2-7]|chủ nhật)'
REPEAT=r'\b(?:mỗi ngày|hằng ngày|hàng ngày|hàng tuần|hằng tuần|mỗi tuần|mỗi\s+(?=thứ|chủ nhật))'

@dataclass
class ScheduleDetails:
    cleaned: str
    repeat_kind: str|None=None
    weekdays: tuple=()
    reference: str|None=None
    delete_scope: str|None=None
    range_start: datetime|None=None
    range_end: datetime|None=None
    error: str|None=None

def schedule_details(text,now,lookup=False):
    value=normalize_time(text).lower()
    if lookup:
        month_words=NUMBER_WORD+r'(?:\s+(?!năm \d{4}\b)'+NUMBER_WORD+r')*'
        spoken=rf'\bngày (?P<day>\d{{1,2}}|{NUMBER}) tháng (?P<month>\d{{1,2}}|{month_words})(?: năm (?P<year>\d{{4}}))?\b'
        def calendar(match):
            d=match['day'] if match['day'].isdigit() else _number(match['day'])
            m=match['month'] if match['month'].isdigit() else _number(match['month'])
            return f"{d}/{m}"+(f"/{match['year']}" if match['year'] else '')
        value=re.sub(spoken,calendar,value,flags=re.I)
    # Normalize weekday lists where 'thứ' is omitted after the first weekday.
    value=re.sub(r'(thứ [2-7])\s+và\s+([2-7])\b',r'\1 và thứ \2',value)
    details=ScheduleDetails(value)
    spans=[]
    reference=re.search(r'\b(?:lời nhắc|lịch nhắc|lịch)\s+(?P<reference>(?:(?:tôi|mình|em)\s+)?(?:vừa tạo|mới tạo|vừa đặt|vừa nhắc đến|vừa nói đến|đó|này))\b',value)
    if reference:
        details.reference='created' if re.search(r'tạo|đặt',reference['reference']) else 'mentioned'
        spans.append(reference.span('reference'))
    scope=re.search(r'\b(?:cả (?:lịch|chuỗi)|toàn bộ (?:lịch|chuỗi)|tất cả các lần|một lần|lần này|riêng lần)\b',value)
    if scope:
        details.delete_scope='series' if re.search('cả|toàn bộ|tất cả',scope[0]) else 'occurrence'
        # Preserve the noun 'lịch' so 'xóa cả lịch ...' remains a delete command.
        spans.append((scope.start(),scope.end()-4) if scope[0].endswith('lịch') else scope.span())
    repeat=list(re.finditer(REPEAT,value))
    if not repeat and re.fullmatch(rf'{WEEKDAY}(?:\s+(?:và|,)\s*{WEEKDAY})+',value):
        details.repeat_kind='weekly'
        weekdays=list(re.finditer(WEEKDAY,value))
        details.weekdays=tuple(sorted({6 if m[0]=='chủ nhật' else int(re.search(r'\d',m[0])[0])-2 for m in weekdays}))
        spans.append((0,len(value)))
    if repeat:
        details.repeat_kind='daily' if any('ngày' in m[0] for m in repeat) else 'weekly'
        spans.extend(m.span() for m in repeat)
        weekdays=list(re.finditer(WEEKDAY,value))
        details.weekdays=tuple(sorted({6 if m[0]=='chủ nhật' else int(re.search(r'\d',m[0])[0])-2 for m in weekdays}))
        if details.repeat_kind=='daily' and weekdays:
            details.error='Bạn muốn nhắc mỗi ngày hay vào các thứ đã nêu?'
        # Weekdays belong to the recurrence, not separate competing dates.
        spans.extend(m.span() for m in weekdays)
        for m in re.finditer(r'\s+(?:và|,)\s*(?=thứ|chủ nhật)',value):spans.append(m.span())
        if re.search(r'\bsau\s+\d+\s+(?:phút|giờ|tiếng)\b|\b\d+\s+(?:phút|giờ|tiếng)\s+nữa\b',value):
            details.error='Với lịch lặp, bạn hãy nêu giờ cố định, ví dụ mỗi ngày lúc 8 giờ.'
    if re.search(r'\b(?:mỗi tháng|hàng tháng|hằng tháng|mỗi năm|cuối tuần|ngày làm việc|mỗi\s+\d+\s*(?:phút|giờ|tiếng|ngày|tuần))\b',value):
        details.error='Hiện hỗ trợ mỗi ngày hoặc các thứ cụ thể hàng tuần. Bạn hãy nêu rõ ngày và giờ.'
    if lookup:
        start=local(now).replace(hour=0,minute=0,second=0,microsecond=0)
        week=re.search(r'\btuần (này|sau)\b',value)
        if week:
            next_monday = start + timedelta(days=7 - start.weekday())
            if week[1] == 'này':
                details.range_start, details.range_end = local(now), next_monday
            else:
                details.range_start, details.range_end = next_monday, next_monday + timedelta(days=7)
            spans.append(week.span())
        boundary=rf'(?:\d{{1,2}}/\d{{1,2}}(?:/\d{{4}})?|hôm nay|ngày mai|ngày kia|{WEEKDAY})'
        explicit=re.search(rf'\btừ\s+(?:ngày\s+)?({boundary})\s+đến\s+(?:ngày\s+)?({boundary})\b',value)
        if explicit:
            def parse(part):
                if part in ('hôm nay','ngày mai','ngày kia'):return start+timedelta(days={'hôm nay':0,'ngày mai':1,'ngày kia':2}[part])
                if part.startswith('thứ ') or part=='chủ nhật':
                    target=6 if part=='chủ nhật' else int(part[-1])-2
                    return start+timedelta(days=(target-start.weekday())%7)
                numbers=list(map(int,part.split('/')))
                return datetime(numbers[2] if len(numbers)==3 else start.year,numbers[1],numbers[0],tzinfo=start.tzinfo)
            try:
                lower,upper=parse(explicit[1]),parse(explicit[2])+timedelta(days=1)
                if upper<=lower or (upper-lower).days>366:raise ValueError()
                details.range_start,details.range_end=lower,upper
            except ValueError:details.error='Khoảng ngày không hợp lệ; hãy nêu ngày bắt đầu/kết thúc trong tối đa 366 ngày.'
            spans.append(explicit.span())
        if details.range_start and re.search(r'\bsắp tới\b',value):
            details.range_start=max(details.range_start,local(now))
    chars=list(value)
    for a,b in spans:chars[a:b]=' '*(b-a)
    details.cleaned=' '.join(''.join(chars).split()).strip(' ,')
    return details
