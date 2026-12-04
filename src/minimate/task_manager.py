"""Task manager for study-session actions and device-facing responses."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace, field
from uuid import uuid4
from .recurrence import local
from .session_storage import session_deadline
from time import perf_counter
import math
from datetime import datetime, timedelta
from enum import Enum
import re
from typing import Protocol

from .intent_baseline import IntentResult, KeywordIntentClassifier
from .faq import FAQResponder, KnowledgeResponder
from .text_norm import NUMBER, _number, normalize_time, duration_minutes, negated_action, rule_text as normalize
from .storage import SQLiteStore
from .slot_normalizer import CREATE, DELETE, LOOKUP, ReminderSlots, normalize_joint_reminder_slots
from .day_periods import resolve_clock


CLOCK_TARGET = r'\b(?:tới|đến)\s+(?:\d{1,2}\s*(?:giờ|h|:)|trưa|chiều|tối|đêm|mai|cuối tuần|tết)'
CURRENT_TIME = r'\b(?:hiện tại|bây giờ).{0,20}mấy giờ\b|\bmấy giờ rồi\b|\bhôm nay.{0,15}thứ mấy\b'
TRAVEL = r'\btừ\s+\S+.{0,30}\b(?:tới|đến)\s+\S+'
EXTERNAL_CHECK = re.compile(
    rf'{CLOCK_TARGET}|{CURRENT_TIME}|{TRAVEL}|\bmất\s+(?:bao lâu|mấy (?:phút|tiếng|giờ|ngày|năm))\b'
    r'|\b(?:đơn hàng|chuyến hàng|pin|wifi|mạng|file|video|nhạc|xe buýt|máy bay|trận đấu|trận bóng)\b')
SESSION_TOPIC = re.compile(r'\b(?:phiên|tập trung|pomodoro|bộ đếm|đồng hồ|đã học|học được|buổi học|lượt học|hết giờ|hết phiên)\b')
REMAINING_QUERY = re.compile(
    r'(?:còn (?:lại |khoảng )?(?:bao lâu|mấy phút|bao nhiêu phút|bao nhiêu thời gian|lâu không)(?: nữa)?'
    r'|sắp hết (?:giờ(?: chưa)?|chưa)|thời gian còn lại'
    r'|(?:(?:tôi |mình |em |tớ |anh |chị |bạn )?(?:còn (?:phải )?)?)học (?:thêm )?(?:bao lâu|mấy phút|bao nhiêu phút)(?: nữa)?)')
REPEAT_CUE = r'\b(?:(?:nói|nhắc|đọc|lặp|phát|nghe) lại|vừa (?:nói|bảo) gì|nghe (?:không|chưa) rõ|chậm lại)\b'
EXTERNAL_REPEAT = r'\bnói lại với\b|\b(?:sách|truyện|thơ|phim|bài hát|nhạc|video|tin nhắn|email|mật khẩu|chuyện)\b'
GENERAL_QUERY = r'\b(?:mấy giờ rồi|thứ mấy|nắng hay mưa|có bao nhiêu|thế nào|ra sao|là gì|thời tiết|giá vàng|tỉ số|tỷ số)\b'
THANKS = r'\b(?:cảm ơn|cám ơn|thanks|thank)\b'
GREETING = rf'\b(?:chào|hello|hi|hey|alo|tạm biệt|bye|hẹn gặp lại)\b|{THANKS}'
SESSION_COMMAND = re.compile(
    r'\b(?:bắt đầu|khởi động|hủy|huỷ|dừng|tạm dừng|tiếp tục|kết thúc|bật|tắt)\s+'
    r'(?:phiên(?: học)?|học|buổi học|tập trung|đồng hồ|bộ đếm|pomodoro)\b')


def _mixed_commands(text):
    focus = SESSION_COMMAND.search(text)
    reminder = re.search(rf'{CREATE}|{DELETE}|{LOOKUP}', text)
    if not focus or not reminder:
        return False
    if focus.start() < reminder.start():
        return True
    # A focus verb inside the reminder is its content unless it starts a second command.
    return any(re.search(r'(?:\b(?:và|rồi|sau đó)|[,;.!?])\s*(?:hãy\s+)?$', text[:m.start()])
               for m in SESSION_COMMAND.finditer(text, reminder.end()))


class DeviceState(str, Enum):
    IDLE = "idle"
    LISTENING = "listening"
    PROCESSING = "processing"
    SPEAKING = "speaking"
    CLARIFICATION = "clarification"
    ERROR = "error"


class SessionState(str, Enum):
    IDLE = "idle"
    AWAITING_DURATION = "awaiting_duration"
    ACTIVE = "active"
    PAUSED = "paused"
    CANCELLED = "cancelled"
    COMPLETED = "completed"


@dataclass
class StudySession:
    state: SessionState = SessionState.IDLE
    duration_minutes: int | None = None
    started_at: datetime | None = None

    remaining_seconds: float | None = None
    resumed_at: datetime | None = None
    session_id: str = field(default_factory=lambda:uuid4().hex)

    def deadline(self):
        return session_deadline(asdict(self)) if self.state==SessionState.ACTIVE else None

    def remaining_seconds_at(self,now):
        if self.state==SessionState.PAUSED:return max(0,self.remaining_seconds or 0)
        if self.state!=SessionState.ACTIVE:return None
        end=self.deadline()
        return max(0,(end-local(now)).total_seconds()) if end else None

    def remaining_minutes(self, now: datetime) -> int | None:
        seconds=self.remaining_seconds_at(now)
        return math.ceil(seconds/60) if seconds is not None else None



@dataclass(frozen=True)
class AssistantResponse:
    intent: str
    confidence: float
    action: str
    text: str
    device_state: DeviceState
    session_state: SessionState

    predicted_intent: str = ""
    route: str = ""
    routing_reason: str = "intent"
    latency_ms: dict | None = None
    slots: list[dict[str, str]] | None = None
    sub_action: str = ""

    def to_dict(self) -> dict[str, object]:
        result = asdict(self)
        result["device_state"] = self.device_state.value
        result["session_state"] = self.session_state.value
        return result


class IntentClassifier(Protocol):
    def classify(self, text: str) -> IntentResult: ...


class TaskManager:
    def __init__(
        self,
        classifier: IntentClassifier | None = None,
        store: SQLiteStore | None = None,
        knowledge: KnowledgeResponder | None = None,
    ) -> None:
        self.classifier = classifier or KeywordIntentClassifier()
        self.store = store
        self.knowledge = knowledge or FAQResponder()
        self.routing_reason = "intent"
        self.pending_reminder = None
        self.confirm_reminder = False
        self.pending_delete = []
        self.delete_selection = None
        self.delete_selections = []
        self.pending_delete_scope = None
        self._session_version = None
        self.runtime_started_at = local()
        self.session = self._load_session()
        self.last_response: str | None = self.store.latest_response() if self.store else None

    def _load_session(self) -> StudySession:
        if self.store is None:
            return StudySession()
        saved = self.store.load_session()
        if saved is None:
            return StudySession()
        started_at = datetime.fromisoformat(saved["started_at"]) if saved["started_at"] else None
        self._session_version=saved['version']
        return StudySession(SessionState(saved['state']),saved['duration_minutes'],started_at,
            saved['remaining_seconds'],datetime.fromisoformat(saved['resumed_at']) if saved['resumed_at'] else None,saved['session_id'])

    def handle(self, text: str, now: datetime | None = None, *, log_technical=True, trace=None) -> AssistantResponse:
        from .telemetry import Telemetry, make_record, measure
        from pathlib import Path
        from uuid import uuid4
        trace = trace if trace is not None else {}
        timings = trace.setdefault('timings', {})
        started = perf_counter()
        now = now or datetime.now()
        response = None
        failure = None
        io_start = self.store.persistence_ms if self.store else 0
        stage = 'classifier'
        try:
            with measure(timings,'classifier_ms'):
                result = self.classifier.classify(text)
            slot_dicts = [{'label': k, 'text': v} for k, v in getattr(result, 'slots', ())] if getattr(result, 'slots', ()) else None
            sub_act = getattr(result, 'sub_action', '') or ''
            trace.update(predicted_intent=result.name,confidence=result.confidence,slots=slot_dicts,sub_action=sub_act)
            self.routing_reason = 'intent'
            previous_session = self._session_signature()
            stage = 'dispatch'
            dispatch_io = self.store.persistence_ms if self.store else 0
            try:
                with measure(timings,'dispatch_ms'):
                    response = self._dispatch(result, text, now)
            finally:
                io = (self.store.persistence_ms-dispatch_io) if self.store else 0
                timings['dispatch_ms'] = max(0,timings.get('dispatch_ms',0)-io)
            response = replace(response, predicted_intent=result.name, routing_reason=self.routing_reason, slots=slot_dicts, sub_action=sub_act)
            trace.update(response.to_dict())
            if response.intent != 'repeat_response':
                self.last_response = response.text
            stage = 'persistence'
            if self.store is not None:
                if response.intent=='focus_session_control' and previous_session != self._session_signature():
                    if not self._save_session(now):
                        response=replace(response,action='session_changed',text='Phiên học vừa thay đổi hoặc đã kết thúc. Bạn hãy kiểm tra trạng thái phiên.',
                            session_state=self.session.state,device_state=DeviceState.CLARIFICATION,route='focus.session_changed')
                        self.last_response=response.text
                if self.routing_reason != 'domain_guard':
                    self.store.log_command(text,response.intent,response.confidence,response.action,response.text,now)
        except Exception as error:
            failure = {'stage':stage,'code':type(error).__name__,'message':str(error)}
            trace['error_stage'] = stage
            raise
        finally:
            timings['persistence_ms'] = (self.store.persistence_ms-io_start) if self.store else 0.0
            timings['total_ms'] = (perf_counter()-started)*1000
            if response is not None:
                response = replace(response,latency_ms={
                    key.removesuffix('_ms'): round(value,3) for key,value in timings.items()})
            if log_technical and self.store is not None:
                # Pipeline disables this short record and writes once after TTS instead.
                log_path = None if self.store.database_path == ':memory:' else Path(self.store.database_path).resolve().parent.parent/'logs'/'technical_logs.jsonl'
                record = make_record(request_id=uuid4().hex,created_at=now.astimezone().isoformat(),
                    source='text',text=text,response=response.to_dict() if response else None,
                    trace=trace,timings=dict(asr_ms=0.0,tts_ms=0.0,**timings),error=failure,
                    session_state=self.session.state.value)
                self.telemetry_errors = Telemetry(self.store,log_path).record(record)
        return response

    def _session_signature(self):
        return (self.session.state,self.session.duration_minutes,self.session.started_at,
                self.session.remaining_seconds,self.session.resumed_at,self.session.session_id)

    def _save_session(self,now):
        if self.store:
            version=self.store.save_session(self.session.state.value,self.session.duration_minutes,self.session.started_at,now,
                self.session.remaining_seconds,self.session.resumed_at,self.session.session_id,
                expected_version=self._session_version if self._session_version is not None else -1)
            if version is None:
                self.session=self._load_session()
                return False
            self._session_version=version
        return True

    def refresh_session(self, now=None):
        now=now or datetime.now()
        if self.store:
            saved=self.store.load_session()
            if saved and saved['version']!=self._session_version:self.session=self._load_session()
        if self.session.state==SessionState.ACTIVE and self.session.remaining_seconds_at(now)==0:
            if self.store:
                self.store.complete_due_session(now,self.runtime_started_at)
                self.session=self._load_session()
            else:self.session.state=SessionState.COMPLETED
        return self.session.state

    def _response(self, result: IntentResult, action: str, text: str, device_state: DeviceState) -> AssistantResponse:
        routes = {'start_session':'focus.start', 'cancel_session':'focus.cancel',
                  'request_duration':'focus.pending_duration', 'report_remaining_time':'check.remaining',
                  'report_elapsed_time':'check.elapsed', 'report_status':'check.status',
                  'pause_session':'focus.pause', 'resume_session':'focus.resume',
                  'create_reminder':'reminder.create', 'list_reminders':'reminder.lookup',
                  'confirm_reminder':'reminder.create_confirm', 'confirm_delete':'reminder.delete_confirm',
                  'select_reminder':'reminder.delete_select', 'delete_reminder':'reminder.delete',
                  'answer_faq':'faq.hit', 'faq_not_found':'faq.miss',
                  'request_reminder_details':'reminder.pending_slot',
                  'unsupported_capability':'oos.unsupported',
                  'greet':'greeting.hello', 'farewell':'greeting.bye', 'repeat_response':'response.repeat'}
        prefix = {'focus_session_control':'focus', 'check_focus_session':'check', 'schedule_reminder':'reminder'}.get(result.name, 'oos')
        if action == 'request_clarification' and prefix == 'oos':
            route = 'oos.clarification'
        else:
            route = routes.get(action, prefix + ('.guard_rejected' if action == 'request_clarification' and prefix != 'oos' else '.fallback' if prefix == 'oos' else '.' + action))
        return AssistantResponse(result.name, result.confidence, action, text, device_state, self.session.state, route=route)

    @staticmethod
    def _parse_for_result(result: IntentResult, text: str, now: datetime) -> ReminderSlots:
        return normalize_joint_reminder_slots(
            text, now, getattr(result, 'sub_action', ''), getattr(result, 'slots', ())
        )

    def _dispatch(self, result: IntentResult, text: str, now: datetime) -> AssistantResponse:
        intent = result.name
        sub_act = getattr(result, 'sub_action', '') or ''
        normalized = normalize(normalize_time(text))
        normalized = normalized.strip(' .!?')
        yes = normalized in ('có', 'đồng ý', 'xác nhận', 'lưu', 'đúng', 'đúng rồi', 'ừ', 'ok', 'okay')
        no = normalized in ('hủy', 'thôi', 'bỏ qua', 'không', 'không lưu', 'không xóa', 'đừng xóa')
        parsed = self._parse_for_result(result, text, now)
        if self.pending_delete:
            self.routing_reason = 'pending_delete'
            schedule = IntentResult('schedule_reminder', result.confidence, ())
            if no:
                self.pending_delete, self.delete_selection, self.delete_selections, self.pending_delete_scope = [], None, [], None
                return self._response(schedule, 'cancel_delete', 'Đã hủy thao tác xóa, lời nhắc vẫn được giữ lại.', DeviceState.SPEAKING)
            if self.delete_selections and parsed.delete_scope:
                self.pending_delete_scope = parsed.delete_scope
                return self._confirm_delete(schedule, now)
            choices = self._parse_list_choices(normalized, len(self.pending_delete))
            if choices:
                selected_rows = [self.pending_delete[i - 1] for i in choices]
                self.delete_selections = selected_rows
                self.delete_selection = selected_rows[0] if len(selected_rows) == 1 else None
                if len(selected_rows) == 1:
                    self.store.remember_reminder(selected_rows[0]['id'])
                return self._confirm_delete(schedule, now)
            if parsed.explicit:
                self.pending_delete, self.delete_selection, self.delete_selections, self.pending_delete_scope = [], None, [], None
            else:
                if self.delete_selections and yes:
                    rows = list(self.delete_selections)
                    if any(row.get('repeat_rule') for row in rows) and not self.pending_delete_scope:
                        return self._confirm_delete(schedule, now)
                    scope = self.pending_delete_scope or 'series'
                    if len(rows) == 1:
                        selected = rows[0]
                        deleted = self.store.delete_reminder(selected, scope)
                        self.pending_delete, self.delete_selection, self.delete_selections, self.pending_delete_scope = [], None, [], None
                        message = (f"Đã bỏ lần nhắc {selected['content']} lúc {self._format_reminder_time(selected['occurrence_at'], now)}. Lịch lặp vẫn được giữ." if scope == 'occurrence'
                            else f"Đã hủy cả lịch lặp {selected['content']}." if selected.get('repeat_rule') else f"Đã xóa lời nhắc {selected['content']}.")
                        return self._response(schedule, 'delete_reminder' if deleted else 'reminder_changed', message if deleted else 'Lời nhắc đã thay đổi hoặc không còn tồn tại. Bạn hãy tìm lại.', DeviceState.SPEAKING)
                    deleted_names = []
                    for row in rows:
                        if self.store.delete_reminder(row, scope):
                            deleted_names.append(row['content'])
                    self.pending_delete, self.delete_selection, self.delete_selections, self.pending_delete_scope = [], None, [], None
                    if deleted_names:
                        return self._response(schedule, 'delete_reminder', f"Đã xóa {len(deleted_names)} lời nhắc: {', '.join(deleted_names)}.", DeviceState.SPEAKING)
                    return self._response(schedule, 'reminder_changed', 'Các lời nhắc đã thay đổi hoặc không còn tồn tại. Bạn hãy tìm lại.', DeviceState.SPEAKING)
                return self._response(schedule, 'confirm_delete' if self.delete_selections else 'select_reminder', 'Bạn nói đồng ý để xóa lời nhắc đã chọn, chọn lại số khác, hoặc nói không để giữ lại.' if self.delete_selections else 'Bạn muốn xóa mục số mấy? Bạn có thể nói một số, nhiều số, tất cả, hoặc nói không để hủy.', DeviceState.CLARIFICATION)
        if self.pending_reminder is not None:
            self.routing_reason = 'pending_reminder'
            if no or (parsed.action == 'reject' and parsed.explicit):
                self.pending_reminder = None
                self.confirm_reminder = False
                return self._response(IntentResult('schedule_reminder', result.confidence, ()), 'cancel_pending_reminder', 'Đã hủy yêu cầu vừa rồi.', DeviceState.SPEAKING)
            if self.confirm_reminder and yes:
                return self._handle_reminder(IntentResult('schedule_reminder', result.confidence, (), slots=result.slots, sub_action=sub_act, sub_confidence=getattr(result, 'sub_confidence', 0.0)), text, now, confirmed=True)
            slots = parsed
            if not slots.explicit and slots.action == 'create' and not re.search(r'\b(?:bắt đầu|hủy phiên|dừng học|bật đồng hồ|tạm dừng)\b', normalized) and (slots.day or slots.clock or slots.period or slots.weekdays or slots.error or (intent in ('schedule_reminder', 'out_of_scope') and not self.pending_reminder.content)):
                return self._handle_reminder(IntentResult('schedule_reminder', result.confidence, (), slots=result.slots, sub_action=sub_act, sub_confidence=getattr(result, 'sub_confidence', 0.0)), text, now)
        def clarify():
            return self._response(result, 'request_clarification', 'Bạn hãy nói rõ hành động muốn thực hiện.', DeviceState.CLARIFICATION)
        if self.session.state == SessionState.AWAITING_DURATION and not parsed.explicit:
            pending = IntentResult('focus_session_control', result.confidence, ())
            if no:
                self.routing_reason = 'pending_duration'
                self.session.state = SessionState.CANCELLED
                return self._response(pending, 'cancel_session', 'Đã hủy yêu cầu bắt đầu phiên học.', DeviceState.SPEAKING)
            minutes = duration_minutes(text, bare=True)
            duration_reply = normalize_time(text, duration=True).lower().strip(' .!?')
            reply_shape = re.fullmatch(r'(?:cho (?:mình|tôi|em)\s+)?\d+\s*(?:phút|giờ|tiếng)?(?:\s+(?:và\s+)?\d+\s*phút)?(?:\s+(?:nhé|nha))?', duration_reply)
            if minutes and reply_shape and not negated_action(text):
                self.routing_reason = 'pending_duration'
                self.session = StudySession(SessionState.ACTIVE, minutes, now)
                return self._response(pending, 'start_session', f'Đã bắt đầu phiên học {minutes} phút.', DeviceState.SPEAKING)
        self.routing_reason = 'intent'
        if parsed.explicit and _mixed_commands(normalized):
            self.routing_reason = 'domain_guard'
            return self._response(IntentResult('out_of_scope', result.confidence, ()), 'request_clarification',
                                  'Bạn đang nêu hai yêu cầu cùng lúc. Hãy nói từng yêu cầu một.', DeviceState.CLARIFICATION)
        if intent == 'repeat_response' and not parsed.explicit and re.search(r'\b(?:nhắc lại|đọc lại)\b.*\b(?:lịch|lời nhắc|hẹn)\b', normalized):
            text = re.sub(r'\b(?:nhắc lại|đọc lại)\b', 'xem lịch', normalized, count=1)
            parsed = normalize_joint_reminder_slots(text, now, 'reminder_lookup', getattr(result, 'slots', ()))
        if parsed.explicit:
            self.routing_reason = 'explicit_override' if intent != 'schedule_reminder' else 'intent'
            result = IntentResult('schedule_reminder', result.confidence, ('explicit_reminder',), slots=result.slots, sub_action=sub_act, sub_confidence=getattr(result, 'sub_confidence', 0.0))
            intent = result.name
        session_action=re.search(r'\b(?:tạm dừng|pause|tiếp tục|resume)\b',normalized)
        session_domain=re.search(r'\b(?:học|phiên|tập trung|đồng hồ|bộ đếm|pomodoro)\b',normalized)
        short_action=normalized in ('tạm dừng','pause','tiếp tục','resume') and self.session.state in (SessionState.ACTIVE,SessionState.PAUSED)
        if session_action and (session_domain or short_action) and not parsed.explicit and not re.search(r'\b(?:lịch|nhắc|nhạc|video|phim|điều hòa|camera)\b',normalized):
            self.routing_reason='session_action_override' if intent!='focus_session_control' else 'intent'
            result=IntentResult('focus_session_control',result.confidence,('explicit_session_action',), slots=result.slots, sub_action=sub_act, sub_confidence=getattr(result, 'sub_confidence', 0.0))
            intent=result.name
        if intent in ('out_of_scope', 'repeat_response') and normalized in ('còn bao lâu', 'còn lâu không'):
            self.routing_reason = 'check_override'
            result = IntentResult('check_focus_session', result.confidence, ())
            intent = result.name
        if intent == 'out_of_scope' and normalized in (
            'xin chào', 'chào', 'chào bạn', 'chào minimate', 'tạm biệt', 'hẹn gặp lại', 'minimate', 'minimate ơi'
        ):
            self.routing_reason = 'greeting_override'
            result = IntentResult('greeting', result.confidence, ())
            intent = result.name
        if self._outside_domain(intent, normalized, parsed):
            self.routing_reason = 'domain_guard'
            return self._handle_out_of_scope(IntentResult('out_of_scope', result.confidence, ()), normalized, parsed)
        self.refresh_session(now)
        if intent == "greeting":
            if sub_act == 'greeting_bye' or re.search(r'\b(?:tạm biệt|bye|hẹn gặp lại)\b', normalized):
                return self._response(result, 'farewell', 'Tạm biệt bạn, hẹn gặp lại!', DeviceState.SPEAKING)
            if re.search(THANKS, normalized):
                return self._response(result, 'greet', 'Không có gì, bạn cần mình hỗ trợ gì thêm không?', DeviceState.SPEAKING)
            return self._response(result, "greet", "Chào bạn, mình là MINIMATE. Mình có thể hỗ trợ gì cho bạn?", DeviceState.SPEAKING)
        if intent == "focus_session_control":
            domain = re.search(r'\b(?:học|phiên|tập trung|focus|pomodoro|timer|đồng hồ|bộ đếm|bấm giờ|canh giờ|đếm ngược|tính giờ|đếm giờ|bài giảng|làm bài|luyện đề|ôn bài|kiểm tra lại bài|sửa báo cáo)\b', normalized)
            if (not domain and not short_action) or negated_action(text) or re.search(r'\b(?:điều hòa|camera|đèn)\b', normalized) or re.search(r'\b(?:lịch|nhắc)\b', normalized):
                return clarify()
            pause=bool(re.search(r'\b(?:tạm dừng|pause)\b',normalized))
            resume=bool(re.search(r'\b(?:tiếp tục|resume)\b',normalized))
            if (pause or resume) and re.search(r'\b(?:nhạc|video|phim|điều hòa|camera)\b',normalized):return clarify()
            if (pause or resume) and (pause and resume or re.search(r'\b(?:bắt đầu|khởi động|hủy|kết thúc)\b',normalized)):
                return clarify()
            if (pause or resume) and duration_minutes(text) is not None:
                return self._response(result,'request_clarification','Mình chưa hỗ trợ hẹn giờ tạm dừng. Khi cần nghỉ, bạn cứ nói tạm dừng trực tiếp.',DeviceState.CLARIFICATION)
            if pause:
                if self.session.state==SessionState.PAUSED:
                    return self._response(result,'no_op','Phiên học đã được tạm dừng.',DeviceState.SPEAKING)
                if self.session.state!=SessionState.ACTIVE:
                    return self._response(result,'no_active_session','Hiện chưa có phiên học đang chạy để tạm dừng.',DeviceState.CLARIFICATION)
                self.session.remaining_seconds=self.session.remaining_seconds_at(now)
                self.session.resumed_at=None
                self.session.state=SessionState.PAUSED
                return self._response(result,'pause_session',f'Đã tạm dừng phiên học. Còn khoảng {self.session.remaining_minutes(now)} phút.',DeviceState.SPEAKING)
            if resume:
                if self.session.state==SessionState.ACTIVE:
                    return self._response(result,'no_op','Phiên học đang chạy, không cần tiếp tục lại.',DeviceState.SPEAKING)
                if self.session.state!=SessionState.PAUSED:
                    return self._response(result,'no_paused_session','Hiện chưa có phiên học tạm dừng để tiếp tục.',DeviceState.CLARIFICATION)
                self.session.resumed_at=now
                self.session.state=SessionState.ACTIVE
                return self._response(result,'resume_session',f'Đã tiếp tục phiên học. Còn khoảng {self.session.remaining_minutes(now)} phút.',DeviceState.SPEAKING)
            if re.search(r'\b(?:kéo dài|(?:thêm|cộng)\s+\d+\s*(?:phút|giờ|tiếng))\b',normalized):
                return self._response(result,'unsupported_session_action','Hiện chưa hỗ trợ thay đổi thời lượng phiên đang có.',DeviceState.CLARIFICATION)
            start = bool(re.search(r'\b(?:bắt đầu|bật|bấm giờ|canh|đếm ngược|tính giờ|khởi động|học trong|tập trung|đặt timer)\b', normalized)) or duration_minutes(text) is not None
            cancel = self._is_cancel_request(text)
            if cancel and re.search(r'\b(?:bắt đầu|khởi động|bật)\b', normalized):
                return clarify()
            if not (start or cancel):
                return clarify()
            if self._is_cancel_request(text):
                if self.session.state not in (SessionState.ACTIVE, SessionState.PAUSED, SessionState.AWAITING_DURATION):
                    return self._response(result, "no_active_session", "Hiện chưa có phiên học nào đang chạy.", DeviceState.SPEAKING)
                self.session.state = SessionState.CANCELLED
                return self._response(result, "cancel_session", "Đã hủy phiên học hiện tại.", DeviceState.SPEAKING)
            if self.session.state == SessionState.ACTIVE:
                return self._response(result, 'no_op', 'Hiện đang có một phiên học. Bạn cần hủy phiên này trước khi bắt đầu phiên mới.', DeviceState.SPEAKING)
            if self.session.state == SessionState.PAUSED:
                return self._response(result, 'no_op', 'Bạn đang có phiên học tạm dừng. Hãy nói tiếp tục hoặc hủy phiên cũ trước khi bắt đầu phiên mới.', DeviceState.SPEAKING)
            minutes = self._extract_duration_minutes(text)
            if minutes is None and getattr(result, 'slots', ()):
                for label, span_text in result.slots:
                    if label == 'DURATION':
                        minutes = self._extract_duration_minutes(span_text)
                        if minutes is not None:
                            break
            if minutes is None and re.search(r'\d', normalized):
                self.session.state = SessionState.AWAITING_DURATION
                return self._response(result, 'request_duration', 'Thời lượng phiên học cần từ 1 phút đến 24 giờ. Bạn muốn học bao nhiêu phút?', DeviceState.CLARIFICATION)
            if minutes is None:
                self.session.state = SessionState.AWAITING_DURATION
                return self._response(result, "request_duration", "Bạn muốn bắt đầu phiên học trong bao nhiêu phút?", DeviceState.CLARIFICATION)
            self.session = StudySession(SessionState.ACTIVE, minutes, now)
            return self._response(result, "start_session", f"Đã bắt đầu phiên học {minutes} phút.", DeviceState.SPEAKING)
        if intent == "check_focus_session":
            if self.session.state == SessionState.COMPLETED:
                return self._response(result, 'report_status', 'Phiên học đã kết thúc.', DeviceState.SPEAKING)
            if sub_act == 'check_elapsed' or ('đã học' in normalized and 'bao lâu' in normalized):
                if self.session.state not in (SessionState.ACTIVE,SessionState.PAUSED):
                    return self._response(result, 'no_active_session', 'Hiện chưa có phiên học đang chạy.', DeviceState.SPEAKING)
                elapsed = max(0,int((self.session.duration_minutes*60-self.session.remaining_seconds_at(now))//60))
                return self._response(result, 'report_elapsed_time', f'Bạn đã học được {elapsed} phút.', DeviceState.SPEAKING)
            if sub_act == 'check_remaining' or (not sub_act and (self._is_time_query(text) or REMAINING_QUERY.fullmatch(normalized))):
                remaining = self.session.remaining_minutes(now)
                if remaining is None:
                    return self._response(result, "no_active_session", "Hiện chưa có phiên học nào đang chạy.", DeviceState.SPEAKING)
                return self._response(result, "report_remaining_time", f"Bạn còn khoảng {remaining} phút học.", DeviceState.SPEAKING)
            labels = {SessionState.IDLE: "chưa bắt đầu", SessionState.AWAITING_DURATION: "đang chờ thời lượng học", SessionState.ACTIVE: "đang diễn ra", SessionState.PAUSED: "đang tạm dừng", SessionState.CANCELLED: "đã hủy", SessionState.COMPLETED: "đã kết thúc"}
            return self._response(result, "report_status", f"Phiên học hiện {labels[self.session.state]}.", DeviceState.SPEAKING)
        if intent == "schedule_reminder":
            return self._handle_reminder(result, text, now)
        if intent == "repeat_response":
            return self._response(result, "repeat_response", self.last_response or "Mình chưa có phản hồi nào để nhắc lại.", DeviceState.SPEAKING)
        if intent == "open_question":
            answer = self.knowledge.answer(text)
            if answer:
                return self._response(result, "answer_faq", answer, DeviceState.SPEAKING)
            return self._response(
                result,
                "faq_not_found",
                "Mình chưa có câu trả lời phù hợp cho nội dung này.",
                DeviceState.SPEAKING,
            )
        return self._handle_out_of_scope(result, normalized, parsed)

    @staticmethod
    def _outside_domain(intent, text, parsed):
        if intent == 'check_focus_session':
            return EXTERNAL_CHECK.search(text) or not (SESSION_TOPIC.search(text) or REMAINING_QUERY.fullmatch(text))
        if intent == 'repeat_response':
            return re.search(EXTERNAL_REPEAT, text) or not re.search(REPEAT_CUE, text)
        if intent == 'greeting':
            return not (re.search(GREETING, text) or re.fullmatch(r'minimate(?:\s+ơi)?', text))
        if intent == 'schedule_reminder':
            return not parsed.explicit and (re.search(GENERAL_QUERY, text) or re.search(EXTERNAL_REPEAT, text))
        if intent == 'focus_session_control':
            controls = r'\b(?:bắt đầu|khởi động|bật|tắt|hủy|huỷ|dừng|ngừng|thoát|kết thúc|tiếp tục|pause|resume|kéo dài|thêm|cộng|bấm giờ|canh|đếm ngược|tính giờ|tập trung|học trong|đặt timer)\b'
            return not (re.search(controls, text) or duration_minutes(text) or negated_action(text))
        return False

    def _handle_out_of_scope(self, result: IntentResult, normalized: str, parsed: ReminderSlots) -> AssistantResponse:
        """Distinguish explicit unsupported capabilities from ambiguous/underspecified requests."""
        live_queries = (
            (r'\bthời tiết.{0,25}(?:thế nào|ra sao|có mưa|nắng|lạnh|hôm nay|ngày mai)|\b(?:hôm nay|ngày mai|chiều nay|tối nay|trời).{0,15}(?:nắng hay mưa|có mưa không|có nắng không|có lạnh không)', 'Mình chưa hỗ trợ xem thời tiết.'),
            (rf'{CURRENT_TIME}|\bcòn (?:bao nhiêu phút|mấy phút|bao lâu).{{0,18}}{CLOCK_TARGET}', 'Mình chưa hỗ trợ xem giờ hiện tại hoặc lịch ngày.'),
            (rf'{TRAVEL}.{{0,20}}(?:mất bao lâu|bao xa)', 'Mình chưa hỗ trợ tìm đường hoặc bản đồ.'),
        )
        for pattern, message in live_queries:
            if re.search(pattern, normalized):
                return self._response(result, 'unsupported_capability', message, DeviceState.CLARIFICATION)
        unsupported_patterns = (
            (r'\b(?:đơn hàng|chuyến hàng)\b', 'Mình chưa hỗ trợ tra cứu đơn hàng.'),
            (r'\b(?:giá vàng|giá cả|giá xăng|giá tiền|giá .{1,35}bao nhiêu|bao nhiêu tiền)\b', 'Mình chưa hỗ trợ tra cứu giá cả.'),
            (r'\b(?:phiên dịch|dịch thuật|dịch (?:giúp|cho|câu|từ|đoạn|sang|qua|văn bản|tiếng))\b', 'Mình chưa hỗ trợ dịch thuật.'),
            (r'\b(?:hát|kể (?:chuyện|truyện)|đọc thơ)\b', 'Mình chưa hỗ trợ hát, đọc thơ hoặc kể chuyện.'),
            (r'\b(?:nhắc lại|đọc lại|nói lại)\b.*\b(?:sách|truyện|thơ|phim|bài hát|nhạc|video|mật khẩu)\b', 'Mình chỉ có thể nhắc lại câu trả lời gần nhất của MINIMATE.'),
            (r'\b(?:bật|tắt|mở|đóng|chỉnh|giảm|tăng|điều khiển)\b[^.!?]{0,30}\b(?:điều hòa|máy lạnh)\b',
             'Mình chưa hỗ trợ điều khiển điều hòa.'),
            (r'\b(?:điều hòa|máy lạnh)\b[^.!?]{0,25}\b(?:(?:có\s+)?đang\s+(?:bật|tắt|mở|chạy|để)|(?:đang\s+)?(?:mấy|bao nhiêu)\s+độ)\b',
             'Mình chưa hỗ trợ kiểm tra trạng thái điều hòa.'),
            (r'\b(?:mở|bật|tắt|chụp)\b[^.!?]{0,30}\b(?:camera|máy ảnh|webcam)\b',
             'Mình chưa hỗ trợ mở camera.'),
            (r'\b(?:camera|máy ảnh|webcam)\b[^.!?]{0,25}\b(?:(?:có\s+)?đang\s+(?:bật|tắt|mở|chạy|quay))\b',
             'Mình chưa hỗ trợ kiểm tra trạng thái camera.'),
            (r'\b(?:bật|tắt|mở|đóng|chỉnh|điều khiển)\b[^.!?]{0,30}\b(?:đèn|quạt|tivi|tv|máy chiếu)\b',
             'Mình chưa hỗ trợ điều khiển thiết bị đó.'),
            (r'\b(?:đèn|quạt|tivi|tv|máy chiếu)\b[^.!?]{0,25}\b(?:(?:có\s+)?đang\s+(?:bật|tắt|mở|sáng|chạy))\b',
             'Mình chưa hỗ trợ kiểm tra trạng thái thiết bị đó.'),
            (r'\b(?:mở|phát|bật|tắt|dừng|tạm dừng|chuyển|đổi)\b[^.!?]{0,30}\b(?:nhạc|bài hát|youtube|video|phim|spotify)\b',
             'Mình chưa hỗ trợ phát nhạc hoặc điều khiển đa phương tiện.'),
            (r'\b(?:mở|xóa|tạo|sửa|chỉnh sửa|lưu|di chuyển|sao chép|đóng)\b[^.!?]{0,35}\b(?:file|tệp|thư mục|folder|pdf|word|excel|trình duyệt|ứng dụng|app|lịch sử chat)\b',
             'Mình chưa hỗ trợ thao tác tệp tin hoặc ứng dụng trên máy tính.'),
            (r'\b(?:chỉ đường|tìm đường|mở bản đồ|dẫn đường)\b',
             'Mình chưa hỗ trợ tìm đường hoặc bản đồ.'),
            (r'\bnói lại với\b|\b(?:gửi|nhắn|gọi)\b[^.!?]{0,30}\b(?:tin nhắn|email|thư|điện thoại|zalo|facebook)\b',
             'Mình chưa hỗ trợ gọi điện hoặc gửi tin nhắn.'),
            (r'\b(?:xem|kiểm tra|dự báo)\b[^.!?]{0,25}\b(?:thời tiết)\b',
             'Mình chưa hỗ trợ xem thời tiết.'),
        )
        is_question = bool(re.search(r'\b(?:là gì|hoạt động như thế nào|hoạt động ra sao|tại sao|vì sao|nghĩa là gì|giải thích)\b', normalized))
        if not is_question:
            for pattern, message in unsupported_patterns:
                if re.search(pattern, normalized):
                    return self._response(result, 'unsupported_capability', message, DeviceState.CLARIFICATION)
        if not parsed.explicit and (parsed.day is not None or parsed.clock is not None or parsed.weekdays) and not parsed.content:
            return self._response(
                result,
                'request_clarification',
                'Bạn muốn tạo lời nhắc hay xem lịch vào thời điểm đó?',
                DeviceState.CLARIFICATION,
            )
        if re.fullmatch(r'(?:(?:cái|việc|thứ|phần|mục)\s+(?:đó|này|kia|vừa rồi|lúc nãy)|nó)', normalized):
            return self._response(
                result,
                'request_clarification',
                'Bạn đang nói đến phiên học hay lời nhắc nào?',
                DeviceState.CLARIFICATION,
            )
        return self._response(
            result,
            'request_clarification',
            'Mình chưa rõ yêu cầu của bạn. Mình hỗ trợ bấm giờ học, quản lý lời nhắc và hỏi đáp học tập.',
            DeviceState.CLARIFICATION,
        )

    @staticmethod
    def _extract_duration_minutes(text: str) -> int | None:
        return duration_minutes(text)

    def _handle_reminder(self, result, text, now, confirmed=False):
        from .recurrence import local, next_occurrence, recurrence_label
        incoming = self._parse_for_result(result, text, now)
        if not confirmed:
            if incoming.action == 'delete':
                self.pending_reminder, self.confirm_reminder = None, False
                if incoming.error or not (incoming.reference or incoming.content or incoming.day or incoming.clock):
                    return self._response(result,'request_delete_details',incoming.error or 'Bạn muốn xóa lời nhắc nào? Hãy nêu nội dung hoặc ngày.',DeviceState.CLARIFICATION)
                if self.store is None:
                    return self._response(result,'storage_unavailable','Chưa có kết nối lưu trữ.',DeviceState.ERROR)
                if incoming.reference:
                    target = self.store.referenced_reminder(incoming.reference)
                    self.pending_delete = [target] if target else []
                    if target:
                        target['occurrence_at'] = target.get('next_due_at')
                        if incoming.day and local(target['next_due_at'] or target['reminder_at']).date()!=incoming.day:
                            self.pending_delete = []
                else:
                    self.pending_delete = self.store.find_reminders(incoming.content,incoming.day,incoming.clock)
                self.delete_selection = None
                self.delete_selections = []
                self.pending_delete_scope = incoming.delete_scope
                if not self.pending_delete:
                    return self._response(result,'reminder_not_found','Không tìm thấy lời nhắc phù hợp. Bạn hãy nêu lại nội dung hoặc ngày.',DeviceState.SPEAKING)
                if len(self.pending_delete)==1:
                    self.delete_selection=self.pending_delete[0]
                    self.delete_selections=[self.pending_delete[0]]
                    self.store.remember_reminder(self.delete_selection['id'])
                    return self._confirm_delete(result, now)
                listing='\n'.join(f"{i}. {r['content']} — {self._format_reminder_time(r.get('occurrence_at') or r['reminder_at'], now)}" for i,r in enumerate(self.pending_delete,1))
                return self._response(result,'select_reminder','Tìm thấy nhiều lời nhắc:\n'+listing+'\nBạn muốn xóa mục số mấy? Bạn có thể nói một số, nhiều số hoặc tất cả.',DeviceState.CLARIFICATION)
            if incoming.action == 'unsupported':
                return self._response(result,'reminder_action_not_supported','Mình chưa hỗ trợ sửa lời nhắc trực tiếp. Bạn có thể xóa lịch cũ rồi tạo lại.',DeviceState.CLARIFICATION)
            if incoming.action == 'reject':
                return self._response(result,'reminder_action_not_supported','Được rồi, mình không tạo lời nhắc này.',DeviceState.CLARIFICATION)
            if incoming.error and (not incoming.time_error or incoming.error != incoming.time_error or incoming.action != 'create'):
                return self._response(result,'request_reminder_details',incoming.error,DeviceState.CLARIFICATION)
            if incoming.action=='lookup':
                if not self.store:
                    return self._response(result,'storage_unavailable','Chưa có kết nối lưu trữ.',DeviceState.ERROR)
                start,end=incoming.range_start,incoming.range_end
                if incoming.day and start is None:
                    start=local(datetime.combine(incoming.day,datetime.min.time()))
                    end=start+timedelta(days=1)
                try:
                    rows=self.store.query_reminders(start,end) if start else self.store.upcoming_reminders(now)
                except ValueError as error:
                    return self._response(result,'request_reminder_details',str(error),DeviceState.CLARIFICATION)
                identities={r['id'] for r in rows}
                if len(identities)==1:self.store.remember_reminder(next(iter(identities)))
                else:self.store.clear_reminder_reference('mentioned')
                message = self._format_calendar(rows, now)
                return self._response(result,'list_reminders',message or 'Hiện tại bạn chưa có lời nhắc nào.',DeviceState.SPEAKING)
            pending=self.pending_reminder if not incoming.explicit else None
            period=incoming.period or (pending.period if pending else None)
            # An explicit 24-hour reply may replace an earlier period. Small
            # hours still inherit it: 'tối mai' + '8 giờ' means 20:00.
            if incoming.raw_clock and incoming.raw_clock[0] > 12 and not incoming.period:
                period=None
            slots=ReminderSlots(content=incoming.content or (pending.content if pending else None),
                day=incoming.day or (pending.day if pending else None),clock=incoming.clock or (pending.clock if pending else None),
                explicit=incoming.explicit or bool(pending and pending.explicit),
                repeat_kind=incoming.repeat_kind or (pending.repeat_kind if pending else None),
                weekdays=incoming.weekdays or (pending.weekdays if pending else ()),
                instant=incoming.instant or (pending.instant if pending and not (incoming.day or incoming.raw_clock or incoming.period) else None),
                period=period,raw_clock=incoming.raw_clock or (pending.raw_clock if pending else None),
                period_conflict=incoming.period_conflict or bool(pending and pending.period_conflict and not incoming.period and not (incoming.raw_clock and incoming.raw_clock[0]>12)))
            if slots.raw_clock and not incoming.instant:
                slots.clock,slots.time_error=resolve_clock(slots.raw_clock,slots.period)
            slots.time_error=incoming.time_error or slots.time_error or (
                pending.time_error if pending and not (incoming.raw_clock or incoming.period) else None)
            if slots.period_conflict:
                slots.time_error='Bạn nêu nhiều buổi khác nhau. Hãy chọn một buổi và giờ cụ thể.'
            if not slots.content and not slots.day and not slots.clock and not slots.period and not slots.repeat_kind:
                return self._response(result,'request_reminder_details','Bạn muốn được nhắc việc gì và khi nào?',DeviceState.CLARIFICATION)
            self.pending_reminder=slots
            self.confirm_reminder=False
            if incoming.error or slots.time_error:
                return self._response(result,'request_reminder_details',incoming.error or slots.time_error,DeviceState.CLARIFICATION)
        slots=self.pending_reminder
        missing=[]
        if not slots.content:missing.append('việc cần nhắc')
        if not slots.day and not slots.repeat_kind:missing.append('ngày')
        if not slots.clock:missing.append(f'giờ cụ thể vào buổi {slots.period}' if slots.period else 'giờ cụ thể')
        if slots.repeat_kind=='weekly' and not slots.weekdays:missing.append('thứ trong tuần')
        if missing:
            needed = missing[0] if len(missing) == 1 else ', '.join(missing[:-1]) + ' và ' + missing[-1]
            return self._response(result,'request_reminder_details',f'Bạn cho mình biết thêm {needed}.',DeviceState.CLARIFICATION)
        rule=None
        if slots.repeat_kind:
            rule=dict(frequency=slots.repeat_kind,weekdays=list(slots.weekdays),hour=slots.clock[0],minute=slots.clock[1])
            anchor=local(datetime.combine(slots.day or local(now).date(),datetime.min.time()))
            due=next_occurrence(rule,local(now),anchor)
        else:
            due=slots.instant or datetime.combine(slots.day,datetime.min.time()).replace(hour=slots.clock[0],minute=slots.clock[1],tzinfo=now.tzinfo)
            if due<=now:
                self.confirm_reminder = False
                return self._response(result, 'request_reminder_details',
                    f'Thời điểm {self._format_reminder_time(due, now)} đã qua rồi. Bạn muốn dời sang lúc khác không?',
                    DeviceState.CLARIFICATION)
        suffix=(', '+recurrence_label(rule)) if rule else ''
        if not slots.explicit and not confirmed:
            self.confirm_reminder=True
            return self._response(result,'confirm_reminder',f'Bạn có muốn lưu lời nhắc {slots.content} lúc {self._format_reminder_time(due, now)}{suffix} không?',DeviceState.CLARIFICATION)
        if self.store is None:
            return self._response(result,'storage_unavailable','Chưa có kết nối lưu trữ.',DeviceState.ERROR)
        _, changed = self.store.save_reminder(slots.content, due, now, repeat_rule=rule)
        self.pending_reminder,self.confirm_reminder=None,False
        if not changed:
            return self._response(result, 'reminder_already_exists',
                f'Mình đã lưu lời nhắc {slots.content} lúc {self._format_reminder_time(due, now)} trước đó rồi.', DeviceState.SPEAKING)
        return self._response(result,'create_reminder',f'Mình đã lưu lời nhắc {slots.content} lúc {self._format_reminder_time(due, now)}{suffix}.',DeviceState.SPEAKING)

    @staticmethod
    def _is_cancel_request(text: str) -> bool:
        normalized = normalize(text)
        return bool(re.search(r'\b(?:hủy|dừng|tắt|kết thúc|ngừng|thoát)\b.*\b(?:học|phiên|đồng hồ|bộ đếm|tập trung|focus|pomodoro)\b', normalized))

    @staticmethod
    def _format_calendar(rows, now_or_year):
        ref = local(now_or_year) if isinstance(now_or_year, datetime) else None
        current_year = ref.year if ref is not None else int(now_or_year)
        days = {}
        for row in rows:
            due = local(row['reminder_at'])
            by_time = days.setdefault(due.date(), {})
            tasks = by_time.setdefault((due.hour, due.minute), {})
            content = ' '.join(row['content'].split())
            tasks.setdefault(content.casefold(), content)

        lines = []
        for day, by_time in sorted(days.items()):
            delta = (day - ref.date()).days if ref is not None else None
            if delta == 0:
                prefix = 'Hôm nay'
            elif delta == 1:
                prefix = 'Ngày mai'
            elif delta == 2:
                prefix = 'Ngày kia'
            else:
                prefix = f'Ngày {day.day} tháng {day.month}'
                if day.year != current_year:
                    prefix += f' năm {day.year}'
            groups = []
            for (hour, minute), tasks in sorted(by_time.items()):
                clock = f'{hour} giờ'
                if minute:
                    clock += f' {minute} phút'
                groups.append(f"lúc {clock}: {', '.join(tasks.values())}")
            lines.append(f"{prefix} {', '.join(groups)}.")
        return '\n'.join(lines)

    @staticmethod
    def _format_reminder_time(value, now=None):
        from .recurrence import local
        dt = local(value)
        ref = local(now) if now is not None else local()
        clock = f'{dt.hour} giờ' if dt.minute == 0 else f'{dt.hour} giờ {dt.minute} phút'
        delta = (dt.date() - ref.date()).days
        if delta == 0:
            day_label = 'hôm nay'
        elif delta == 1:
            day_label = 'ngày mai'
        elif delta == 2:
            day_label = 'ngày kia'
        elif dt.year == ref.year:
            day_label = f'ngày {dt.day} tháng {dt.month}'
        else:
            day_label = f'ngày {dt.day} tháng {dt.month} năm {dt.year}'
        return f'{clock} {day_label}'

    @staticmethod
    def _parse_list_choices(normalized: str, total: int) -> list[int] | None:
        """Parse single, multiple, or 'all' spoken/typed list selections (1-based)."""
        if total <= 0 or not normalized:
            return None
        text = normalized.strip(' ,.!?')
        text = re.sub(r'\s+(?:đi|nhé|nha|ạ|giúp\s+(?:mình|tôi|em))$', '', text).strip()
        if re.fullmatch(r'(?:(?:chọn|xóa|hủy|huỷ|bỏ|lấy)\s+)?(?:tất cả|toàn bộ|hết|cả\s+danh sách)(?:\s+(?:các\s+)?(?:mục|lời nhắc|lịch nhắc|lịch|số))?', text):
            return list(range(1, total + 1))
        both = re.fullmatch(r'(?:(?:chọn|xóa|hủy|huỷ|bỏ|lấy)\s+)?cả\s+(hai|ba|2|3)(?:\s+(?:mục|lời nhắc|cái|số))?', text)
        if both:
            count = {'hai': 2, '2': 2, 'ba': 3, '3': 3}[both[1]]
            if count == total:
                return list(range(1, total + 1))
        body = re.sub(r'^(?:chọn|xóa|hủy|huỷ|bỏ|lấy)\s+', '', text).strip()
        if not body:
            return None
        parts = [p.strip() for p in re.split(r'\s*(?:,|;|và|với|\+)\s*|\s+(?=số\s+|mục\s+)', body) if p.strip()]
        if not parts:
            return None
        item_re = re.compile(rf'(?:(?:cái|mục|lời nhắc|dòng)\s+)?(?:số\s+|thứ\s+)?(?P<value>\d+|{NUMBER})')
        first_re = re.compile(r'(?:(?:cái|mục|lời nhắc|dòng)\s+)?(?:đầu tiên|thứ nhất)')
        indices: list[int] = []
        for part in parts:
            if first_re.fullmatch(part):
                idx = 1
            else:
                m = item_re.fullmatch(part)
                if not m:
                    return None
                raw = m['value']
                idx = int(raw) if raw.isdigit() else int(_number(raw))
            if not (1 <= idx <= total):
                return None
            if idx not in indices:
                indices.append(idx)
        return indices or None

    def _confirm_delete(self, result, now=None):
        rows = self.delete_selections or ([self.delete_selection] if self.delete_selection is not None else [])
        if len(rows) == 1:
            row = rows[0]
            if not row.get('repeat_rule') and self.pending_delete_scope == 'occurrence':
                self.pending_delete_scope = 'series'
            if row.get('repeat_rule') and not self.pending_delete_scope:
                return self._response(result, 'select_delete_scope', f"Lời nhắc '{row['content']}' là lịch lặp. Bạn muốn xóa cả lịch hay chỉ bỏ lần này?", DeviceState.CLARIFICATION)
            if self.pending_delete_scope == 'occurrence' and not row.get('occurrence_at'):
                return self._response(result, 'request_delete_details', 'Bạn hãy nêu ngày của lần muốn bỏ.', DeviceState.CLARIFICATION)
            scope = ' cả lịch lặp' if row.get('repeat_rule') and self.pending_delete_scope == 'series' else ' riêng lần này' if self.pending_delete_scope == 'occurrence' else ''
            return self._response(result, 'confirm_delete', f"Bạn có chắc muốn xóa{scope} lời nhắc '{row['content']}' lúc {self._format_reminder_time(row.get('occurrence_at') or row['reminder_at'], now)} không? Nói đồng ý để xóa hoặc không để giữ lại.", DeviceState.CLARIFICATION)
        has_repeat = any(r.get('repeat_rule') for r in rows)
        if not has_repeat and self.pending_delete_scope == 'occurrence':
            self.pending_delete_scope = 'series'
        if has_repeat and not self.pending_delete_scope:
            return self._response(result, 'select_delete_scope', "Trong các mục đã chọn có lịch lặp. Bạn muốn xóa cả lịch hay chỉ bỏ lần này?", DeviceState.CLARIFICATION)
        if self.pending_delete_scope == 'occurrence' and any(r.get('repeat_rule') and not r.get('occurrence_at') for r in rows):
            return self._response(result, 'request_delete_details', 'Bạn hãy nêu ngày của lần muốn bỏ.', DeviceState.CLARIFICATION)
        summary = ', '.join(f"{r['content']} lúc {self._format_reminder_time(r.get('occurrence_at') or r['reminder_at'], now)}" for r in rows)
        return self._response(result, 'confirm_delete', f"Bạn có chắc muốn xóa {len(rows)} lời nhắc: {summary} không? Nói đồng ý để xóa hoặc không để giữ lại.", DeviceState.CLARIFICATION)

    @staticmethod
    def _is_time_query(text: str) -> bool:
        normalized = normalize(text)
        return bool(re.search(
            r'\b(?:còn|cần|phải)\b[^.!?]{0,60}\b(?:bao lâu|mấy phút|bao nhiêu (?:phút|thời gian))\b'
            r'|\bhọc\s+(?:thêm\s+)?bao lâu\s+nữa\b'
            r'|\b(?:thời gian còn lại|sắp hết giờ|còn lâu không)\b', normalized))


    @staticmethod
    def _is_schedule_lookup(text: str) -> bool:
        normalized = normalize(text)
        return any(phrase in normalized for phrase in ("lịch đã lưu", "xem lịch", "tra cứu lịch", "có lịch gì"))

