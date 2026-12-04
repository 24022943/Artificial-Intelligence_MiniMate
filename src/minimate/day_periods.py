"""Five Vietnamese day periods used to interpret reminder wall-clock times."""

PERIOD_PATTERN = r'(?:rạng sáng|sáng sớm|(?:buổi|ban)\s+(?:sáng|trưa|chiều|tối|đêm)|sáng|trưa|chiều|tối|đêm|khuya)'
# Boundaries other than morning are approximate and intentionally overlap.
# An hour at a shared boundary may be described by either adjacent period.
PERIOD_HOURS = {
    'sáng': frozenset(range(1, 11)),
    'trưa': frozenset((11, 12, 13)),
    'chiều': frozenset(range(13, 19)),
    'tối': frozenset(range(18, 23)),
    'đêm': frozenset((22, 23, 0, 1, 2, 3)),
}


def canonical_period(value):
    value = value.lower().strip()
    if value in ('rạng sáng', 'sáng sớm'):
        return 'sáng'
    if value == 'khuya':
        return 'đêm'
    return value.split()[-1]


def resolve_clock(raw_clock, period=None):
    """Resolve a spoken 12/24-hour clock, never silently contradicting a period."""
    hour, minute = raw_clock
    if not (0 <= hour <= 23 and 0 <= minute <= 59):
        return None, 'Giờ hoặc phút không hợp lệ. Bạn hãy nói lại thời điểm.'
    if not period:
        return (hour, minute), None
    # Explicit hours 13..23 (and 0) already use the 24-hour clock.
    candidates = {hour} if hour == 0 or hour > 12 else {hour % 12, hour % 12 + 12}
    matches = candidates & PERIOD_HOURS[period]
    if len(matches) != 1:
        return None, f'Giờ bạn nêu không khớp với buổi {period}. Bạn hãy nói lại giờ và buổi.'
    return (matches.pop(), minute), None
