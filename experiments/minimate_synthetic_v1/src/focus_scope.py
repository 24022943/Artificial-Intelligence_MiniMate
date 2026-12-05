"""Detect explicit requests to extend an existing focus session."""

import re
import unicodedata

from common import normalize


def _fold(text):
    decomposed = unicodedata.normalize("NFD", text.lower().replace("đ", "d"))
    return normalize("".join(c for c in decomposed if not unicodedata.combining(c)))


_ACTION = re.compile(r"\b(?:gia han|keo dai|noi them|noi dai|tang|cong them|them)\b")
_SESSION = re.compile(r"\b(?:phien|luot|gio|dong ho|bo dem|pomodoro)\b")
_DURATION = re.compile(r"\b(?:phut|giay|tieng|thoi luong|thoi gian)\b")
_STUDY = re.compile(r"\b(?:hoc|tap trung|on bai|pomodoro)\b")
_OTHER_TASK = re.compile(r"\b(?:nhac|minh muon biet|giai thich|dinh nghia|la gi|tai sao|vi sao|lam sao|huong dan|con bao nhieu|con bao lau|con may phut|keo dai bao lau|keo dai bao nhieu|keo dai may phut|gia han duoc bao lau)\b")
_NEW_SESSION = re.compile(r"\b(?:bat dau|khoi dong|mo|tao)\b.{0,45}\b(?:phien moi|luot moi|phien hoc moi|luot hoc moi)\b")


def _is_retrospective_question(folded, action):
    return bool(re.search(r"\b(?:da|vua)\b", folded[:action.start()])
                and re.search(r"\b(?:chua|roi|khong)(?: a| ha| nhi)?\s*$", folded))


def is_extension_request(text):
    folded = _fold(text)
    action = _ACTION.search(folded)
    if not action or not _SESSION.search(folded):
        return False
    if (_OTHER_TASK.search(folded) or _NEW_SESSION.search(folded)
            or re.search(r"\bbang (?:mot )?(?:phien|luot)(?: hoc| tap trung)? moi\b", folded)):
        return False
    if _is_retrospective_question(folded, action):
        return False
    if action.group() in {"gia han", "keo dai", "noi them", "noi dai"}:
        return True
    return bool(_DURATION.search(folded) and (_STUDY.search(folded) or
                re.search(r"\b(?:dang chay|hien tai|phien nay|luot nay)\b", folded)))


def focus_scope_override(text):
    if is_extension_request(text):
        return "out_of_scope"
    folded = _fold(text)
    action = _ACTION.search(folded)
    if action and _SESSION.search(folded) and _is_retrospective_question(folded, action):
        return "clarify"
    return None


def focus_scope_overrides(texts, enabled):
    return [focus_scope_override(text) if enabled else None for text in texts]
