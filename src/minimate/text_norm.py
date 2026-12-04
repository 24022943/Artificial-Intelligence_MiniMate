"""Vietnamese text utilities. Preserve accents and leave classifier input untouched."""
import re
import unicodedata

DIGITS = dict(zip('không một hai ba bốn năm sáu bảy tám chín'.split(), range(10)))
DIGITS.update({'mốt': 1, 'tư': 4, 'lăm': 5})
NUMBER_WORD = r'(?:không|một|hai|ba|bốn|năm|sáu|bảy|tám|chín|mốt|tư|lăm|mười|mươi|trăm|linh|lẻ)'
NUMBER = NUMBER_WORD + r'(?:\s+' + NUMBER_WORD + r')*'


def clean_text(text):
    return ' '.join(unicodedata.normalize('NFC', text).split())


def rule_text(text):
    return normalize_time(text).lower().strip(' .!?')


def _number(words):
    total = current = 0
    last_kind = None
    for word in words.lower().split():
        if word in DIGITS:
            digit = DIGITS[word]
            if last_kind == 'digit' and 2 <= current <= 9 and 1 <= digit <= 9:
                # Colloquial Vietnamese shorthand omitting 'mươi': 'hai năm' -> 25, 'ba hai' -> 32.
                current = current * 10 + digit
                last_kind = 'compound'
            elif last_kind == 'digit' and current == 0 and 1 <= digit <= 9:
                # Leading zero minute/day: 'không năm' -> 5.
                current = digit
                last_kind = 'compound'
            else:
                current += digit
                last_kind = 'digit'
        elif word == 'mười':
            current += 10
            last_kind = 'ten'
        elif word == 'mươi':
            current = current * 10 if current else 10
            last_kind = 'ty'
        elif word == 'trăm':
            total += (current or 1) * 100
            current = 0
            last_kind = 'hundred'
        elif word in ('linh', 'lẻ'):
            last_kind = 'linh'
    return str(total + current)


def normalize_time(text, *, duration=False):
    text = clean_text(text)
    for word, digit in {'hai':'2','ba':'3','tư':'4','bốn':'4','năm':'5','sáu':'6','bảy':'7'}.items():
        text = re.sub(r'\bthứ ' + word + r'\b', 'thứ ' + digit, text, flags=re.I)
    text = re.sub(r'ba phần tư (?:tiếng|giờ)', '45 phút', text, flags=re.I)
    text = re.sub(r'nửa (?:tiếng|giờ)', '30 phút', text, flags=re.I)
    text = re.sub(r'\b(' + NUMBER + r')\s+(?=giờ\b|phút\b|tiếng\b|ngày\b)', lambda m: _number(m[1]) + ' ', text, flags=re.I)
    text = re.sub(r'(?<=kém )' + NUMBER, lambda m: _number(m[0]), text, flags=re.I)
    text = re.sub(r'\b(\d+)\s*tiếng\s*rưỡi\b', lambda m: str(int(m[1])*60+30)+' phút', text, flags=re.I)
    if duration:
        text = re.sub(r'\b(\d+)\s*giờ\s*rưỡi\b', lambda m: str(int(m[1])*60+30)+' phút', text, flags=re.I)
    else:
        text = re.sub(r'\b(\d{1,2})\s*giờ\s*rưỡi\b', r'\1:30', text, flags=re.I)
    def before(m):
        h, minutes = int(m[1]), int(m[2])
        if not (0 <= h <= 23 and 0 < minutes < 60):
            return '25:99'
        return f'{(h-1)%24}:{60-minutes:02d}'
    if not duration:
        text = re.sub(r'\b(\d{1,2})\s*giờ\s*kém\s*(\d+)(?:\s*phút)?', before, text, flags=re.I)
        # Convert spoken minutes immediately after '<hour> giờ' even when 'phút' is omitted
        # (e.g. 'tám giờ hai năm', 'tám giờ ba hai tối mai'), while leaving phrases like
        # '8 giờ ba mẹ gọi' untouched.
        minute_tail = r'(?=$|[\s,.!?]+(?:sáng|trưa|chiều|tối|đêm|mai|nay|hôm\s+nay|ngày\s+mai|ngày\s+kia|ngày\s+mốt|thứ\s*[2-7]|chủ\s+nhật|hàng|hằng|mỗi)\b|[,.!?])'
        def clock_minutes(match):
            prefix, raw_min, rest = match[1], match[2], match[3]
            words = raw_min.split()
            value = int(_number(raw_min))
            if not (0 <= value <= 59):
                return match[0]
            if len(words) == 1 and not re.match(minute_tail, rest, flags=re.I):
                return match[0]
            return f'{prefix}{value}{rest}'
        text = re.sub(r'(\b\d{1,2}\s*(?:giờ|h)\s+)(' + NUMBER + r')\b(.*)', clock_minutes, text, flags=re.I)
    # Retained for typed input; ASR need not produce this shorthand.
    text = re.sub(r'\b(\d+)\s*p\b', r'\1 phút', text, flags=re.I)
    return text


def negated_action(text):
    text = clean_text(text).lower()
    return bool(re.search(r'\b(?:không|chưa|đừng|chớ)\s+(?:(?:muốn|cần|hãy)\s+)?(?:bắt đầu|học|bật|tắt|nhắc|xóa|huỷ|hủy|tạo|đặt|tạm dừng|pause|resume|dừng|kết thúc|tiếp tục)\b', text))


def duration_minutes(text, bare=False):
    text = normalize_time(text, duration=True).lower().strip(' .!?')
    matches = list(re.finditer(r'(?<![\w.\-])(\d+)\s*(phút|giờ|tiếng)\b', text))
    if matches:
        # Accept one duration or a contiguous compound: 1 giờ 30 phút.
        if len(matches) > 2 or (len(matches) == 2 and
                (matches[0][2] not in ('giờ', 'tiếng') or matches[1][2] != 'phút' or text[matches[0].end():matches[1].start()].strip() not in ('', 'và'))):
            return None
        if len(matches) == 2 and int(matches[1][1]) >= 60:
            return None
        remainder = list(text)
        for match in matches:
            remainder[match.start():match.end()] = ' ' * (match.end()-match.start())
        # Reject partial parses such as '1 tiếng 30 rưỡi', not just the first unit.
        if re.search(r'\d|\b(?:rưỡi|kém)\b', ''.join(remainder)) or re.search(r'\b(?:phút|giờ|tiếng)\b', text[matches[-1].end():]):
            return None
        amount = sum(int(m[1]) * (60 if m[2] in ('giờ', 'tiếng') else 1) for m in matches)
        return amount if 0 < amount <= 1440 else None
    if bare:
        match = re.fullmatch(r'(?:cho (?:mình|tôi|em)\s+)?(\d+)(?:\s+(?:nhé|nha))?', text)
        if match and 0 < int(match[1]) <= 1440:
            return int(match[1])
    return None
