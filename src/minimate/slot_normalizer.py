"""Self-contained value normalizer & deterministic validator for 3-Head Joint NLU (`hf_joint_v3`).

Trusts the 3-head model for:
  - sub_action (`reminder_create`, `reminder_lookup`, `reminder_delete`)
  - BIO slots (`TASK`, `DATE`, `TIME`, `PERIOD`, `RELATIVE`, `REPEAT`)
and focuses strictly on deterministic value conversion (date/clock/instant/recurrence)
and safety validation (negation, invalid calendar dates, period/hour conflicts, multi-time).
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta
import re

from .day_periods import PERIOD_PATTERN, canonical_period, resolve_clock
from .recurrence import local
from .schedule_parser import WEEKDAY, schedule_details
from .text_norm import NUMBER, NUMBER_WORD, _number, negated_action, normalize_time


@dataclass
class ReminderSlots:
    action: str = "create"
    content: str | None = None
    day: date | None = None
    clock: tuple[int, int] | None = None
    explicit: bool = False
    error: str | None = None
    repeat_kind: str | None = None
    weekdays: tuple = ()
    reference: str | None = None
    delete_scope: str | None = None
    range_start: datetime | None = None
    range_end: datetime | None = None
    instant: datetime | None = None
    period: str | None = None
    raw_clock: tuple[int, int] | None = None
    time_error: str | None = None
    period_conflict: bool = False


PERSON = r"(?:tôi|mình|tớ|em|anh|chị|bạn|cậu)"
OBJECT = r"(?:lời nhắc|lịch nhắc|lịch|reminder)"
CREATE = rf"\b(?:nhắc\s+{PERSON}|(?:tạo|đặt)\s+(?:lời nhắc|lịch nhắc|reminder|nhắc nhở)|ghi vào lịch|lưu(?:\s+giúp)?\s+{PERSON}\s+lời nhắc)\b"
DELETE = rf"\b(?:xóa|huỷ|hủy|bỏ)\s+(?:giúp\s+{PERSON}\s+)?{OBJECT}\b"
LOOKUP = (
    rf"\b(?:xem|tra cứu|liệt kê)\b[^.!?]*\b{OBJECT}\b"
    r"|\b(?:nhắc lại|đọc lại)\b[^.!?]*\b(?:lời nhắc|lịch nhắc|lịch học|lịch)\b"
    r"|\bcó (?:lịch|việc|lời nhắc) gì\b|\blịch đã lưu\b"
    r"|\b(?:đọc|liệt kê)\b.*\b(?:việc cần nhớ|việc.*đã hẹn)\b"
    r"|\bcòn mấy việc đã lưu\b|\bcó hẹn gì\b"
)
DATE = rf"\b(?:ngày \d{{1,2}} tháng \d{{1,2}}(?: năm \d{{4}})?|ngày mai|{PERIOD_PATTERN} (?:mai|nay|ngày kia|ngày mốt)|hôm nay|nay|ngày mốt|ngày kia|mai|sau \d+ ngày|\d+ ngày (?:nữa|sau)|thứ [2-7]|chủ nhật|\d{{1,2}}/\d{{1,2}}(?:/\d{{4}})?)\b"
CLOCK = r"(?<![\d/.-])\b(\d{1,2})\s*(?:giờ|h|:)\s*(?:(\d{1,2})(?:\s*phút)?)?\b"
RELATIVE = r"\bsau\s+(\d+)\s*(phút|tiếng|giờ)\b|\b(\d+)\s*(phút|tiếng|giờ)\s+(?:nữa|sau)\b"

MONTH_WORDS = NUMBER_WORD + r"(?:\s+(?!năm \d{4}\b)" + NUMBER_WORD + r")*"
SPOKEN_CALENDAR = rf"\bngày (?P<day>\d{{1,2}}|{NUMBER}) tháng (?P<month>\d{{1,2}}|{MONTH_WORDS})(?: năm (?P<year>\d{{4}}))?\b"


def _normalize_calendar_numbers(text: str) -> str:
    def _conv(match: re.Match[str]) -> str:
        day = match["day"] if match["day"].isdigit() else _number(match["day"])
        month = match["month"] if match["month"].isdigit() else _number(match["month"])
        return f"ngày {day} tháng {month}" + (f" năm {match['year']}" if match["year"] else "")

    return re.sub(SPOKEN_CALENDAR, _conv, normalize_time(text), flags=re.I)


def _parse_date_value(raw_date: str, now: datetime) -> tuple[date | None, str | None]:
    value = _normalize_calendar_numbers(raw_date).lower().strip(" ,.!?")
    match = re.search(DATE, value, re.I)
    if not match:
        return None, None
    token = match[0].lower()
    try:
        if re.fullmatch(r"ngày \d{1,2} tháng \d{1,2}(?: năm \d{4})?", token):
            parts = list(map(int, re.findall(r"\d+", token)))
            return date(parts[2] if len(parts) == 3 else now.year, parts[1], parts[0]), None
        if "/" in token:
            parts = list(map(int, token.split("/")))
            return date(parts[2] if len(parts) == 3 else now.year, parts[1], parts[0]), None
        if token.startswith("thứ ") or token == "chủ nhật":
            target = 6 if token == "chủ nhật" else int(token[-1]) - 2
            return (now + timedelta(days=(target - now.weekday()) % 7)).date(), None
        number = re.search(r"\d+", token)
        days = (
            int(number[0])
            if number
            else (2 if token.endswith(("ngày mốt", "ngày kia")) else (0 if token == "hôm nay" or token.endswith("nay") else 1))
        )
        return (now + timedelta(days=days)).date(), None
    except (OverflowError, ValueError):
        return None, "Ngày này không hợp lệ. Bạn hãy nói lại ngày."


def _parse_clock_value(raw_time: str) -> tuple[int, int] | None:
    norm = normalize_time(raw_time).lower().strip(" ,.!?")
    match = re.search(CLOCK, norm, re.I)
    if match:
        return int(match[1]), int(match[2] or 0)
    bare = re.fullmatch(r"(\d{1,2})", norm)
    if bare:
        return int(bare[1]), 0
    return None


def _parse_relative_value(raw_rel: str, now: datetime) -> tuple[datetime | None, str | None]:
    norm = normalize_time(raw_rel).lower().strip(" ,.!?")
    match = re.search(RELATIVE, norm, re.I)
    if not match:
        return None, None
    amount = int(match[1] or match[3])
    unit = (match[2] or match[4]).lower()
    try:
        if amount <= 0:
            raise ValueError()
        return now + timedelta(minutes=amount * (60 if unit in ("tiếng", "giờ") else 1)), None
    except (OverflowError, ValueError):
        return None, "Khoảng thời gian không hợp lệ."


def normalize_joint_reminder_slots(
    text: str,
    now: datetime,
    sub_action: str,
    model_slots: tuple[tuple[str, str], ...],
) -> ReminderSlots:
    """Convert 3-head model output into validated `ReminderSlots`."""
    slots = ReminderSlots()
    norm_full = _normalize_calendar_numbers(text)

    # 1. Safety guard: negation & unsupported edit actions
    is_reminder_sub = sub_action in ("reminder_create", "reminder_lookup", "reminder_delete")
    has_reminder_cue = bool(re.search(rf"{CREATE}|{DELETE}|\blịch\b|\blời nhắc\b", norm_full, re.I))
    if negated_action(text):
        slots.action = "reject"
        slots.explicit = is_reminder_sub or has_reminder_cue
        return slots
    if re.search(r"\b(?:sửa|đổi)\b.*\b(?:lịch|nhắc)\b", norm_full, re.I):
        slots.action = "unsupported"
        slots.explicit = is_reminder_sub
        return slots
    if re.search(CREATE, norm_full, re.I) and re.search(DELETE, norm_full, re.I):
        slots.error = "Bạn muốn tạo hay xóa lời nhắc? Hãy nói từng yêu cầu."
        slots.explicit = True
        return slots

    # 2. Sub-action directly from the 3-head model (with minimal fallback only if sub_action is empty)
    if sub_action == "reminder_lookup" or (not sub_action and re.search(LOOKUP, norm_full, re.I)):
        slots.action = "lookup"
        slots.explicit = True
    elif sub_action == "reminder_delete" or (not sub_action and re.search(DELETE, norm_full, re.I)):
        slots.action = "delete"
        slots.explicit = True
    else:
        slots.action = "create"
        # Confirmation Guard: only treat create as explicit when the utterance carries an explicit create verb.
        slots.explicit = bool(re.search(CREATE, norm_full, re.I))

    # 3. Calendar extensions (recurrence, lookup ranges, delete scope/reference)
    details = schedule_details(text, now, lookup=(slots.action == "lookup"))
    for key in ("repeat_kind", "weekdays", "reference", "delete_scope", "range_start", "range_end"):
        setattr(slots, key, getattr(details, key))
    if not slots.weekdays:
        wmatches = re.findall(WEEKDAY, norm_full, re.I)
        slots.weekdays = tuple(sorted({6 if m.lower() == "chủ nhật" else int(re.search(r"\d", m)[0]) - 2 for m in wmatches}))
    if details.error:
        slots.error = details.error

    # Group model-extracted slots by entity type
    by_label: dict[str, list[str]] = {}
    for label, span_text in model_slots:
        cleaned = span_text.strip(" ,.!?“”\"")
        if cleaned:
            by_label.setdefault(label, []).append(cleaned)

    # 4. TASK directly from model (skip for lookup or reference-based delete)
    if slots.action in ("create", "delete") and not slots.reference and by_label.get("TASK"):
        task_text = " ".join(by_label["TASK"]).strip()
        task_text = re.sub(r"^(?:phải|cần|muốn|sẽ)\s+", "", task_text, flags=re.I).strip()
        if task_text and any(ch.isalpha() for ch in task_text):
            slots.content = task_text

    # 5. Relative time, Dates, Periods, Clocks (from model slots + safety checks for multi/invalid values)
    rel_matches = list(re.finditer(RELATIVE, details.cleaned, re.I))
    date_matches = list(re.finditer(DATE, _normalize_calendar_numbers(details.cleaned), re.I))
    clock_matches = [
        m for m in re.finditer(CLOCK, details.cleaned, re.I)
        if not any(r.start() <= m.start() < r.end() for r in rel_matches)
    ]

    if slots.action != "lookup" and (
        len(rel_matches) > 1
        or len(clock_matches) > 1
        or len(date_matches) > 1
        or (rel_matches and (date_matches or clock_matches))
    ):
        slots.error = slots.error or "Hãy nêu một thời điểm nhắc cụ thể, không gộp nhiều thời điểm cùng lúc."
        return slots

    # Relative time
    rel_texts = by_label.get("RELATIVE") or ([rel_matches[0][0]] if rel_matches else [])
    if rel_texts and not slots.repeat_kind:
        due, rel_err = _parse_relative_value(rel_texts[0], now)
        if rel_err:
            slots.error = slots.error or rel_err
        elif due is not None:
            slots.day, slots.clock, slots.instant = due.date(), (due.hour, due.minute), due

    # Dates (skip if already resolved by relative instant or lookup range)
    if slots.day is None and not slots.range_start:
        date_candidates = by_label.get("DATE") or ([date_matches[0][0]] if date_matches else [])
        for cand in date_candidates:
            parsed_day, day_err = _parse_date_value(cand, now)
            if day_err:
                slots.error = slots.error or day_err
                break
            if parsed_day is not None:
                slots.day = parsed_day
                break

    # Periods (collect from model PERIOD slots; also validate period conflicts in text)
    period_labels = set()
    for p_txt in by_label.get("PERIOD", []):
        m = re.search(rf"\b{PERIOD_PATTERN}\b", p_txt, re.I)
        if m:
            period_labels.add(canonical_period(m[0]))
    if not period_labels:
        for m in re.finditer(rf"\b{PERIOD_PATTERN}\b", details.cleaned, re.I):
            after = details.cleaned[m.end() :].lstrip().lower()
            before = details.cleaned[: m.start()].rstrip().lower()
            if (m[0].lower() == "sáng" and after.startswith("tạo")) or (m[0].lower() == "đêm" and after.startswith("trắng")):
                continue
            if before.endswith(("bữa", "ăn", "chào", "chào buổi")):
                continue
            period_labels.add(canonical_period(m[0]))
    if len(period_labels) > 1:
        slots.period_conflict = True
        slots.time_error = "Bạn đang nêu nhiều buổi khác nhau. Hãy chọn một buổi và giờ cụ thể."
        slots.error = slots.error or slots.time_error
    elif period_labels:
        slots.period = period_labels.pop()

    # Clock time
    if slots.clock is None and not slots.instant:
        time_candidates = by_label.get("TIME") or ([clock_matches[0][0]] if clock_matches else [])
        for cand in time_candidates:
            raw_clock = _parse_clock_value(cand)
            if raw_clock is not None:
                slots.raw_clock = raw_clock
                slots.clock, clock_err = resolve_clock(raw_clock, slots.period)
                slots.time_error = slots.time_error or clock_err
                slots.error = slots.error or slots.time_error
                break

    if slots.repeat_kind and slots.day is None and slots.action != "delete":
        slots.day = local(now).date()
    return slots
