"""Small, offline FAQ used by MINIMATE's ``open_question`` intent."""

from __future__ import annotations

import re
from .text_norm import clean_text
from typing import Protocol


FAQ_TOPICS: tuple[tuple[tuple[str, ...], str], ...] = (
    (
        ("pomodoro",),
        "Pomodoro là cách học theo phiên ngắn: thường tập trung 25 phút rồi nghỉ 5 phút.",
    ),
    (
        ("tập trung", "mất tập trung"),
        "Để tập trung hơn, hãy chọn một việc nhỏ, tắt thông báo và học trong một phiên có thời lượng rõ ràng.",
    ),
    (
        ("nghỉ giải lao", "giải lao", "nghỉ ngơi"),
        "Sau mỗi phiên học, bạn nên nghỉ ngắn 5 đến 10 phút để mắt và não được hồi phục.",
    ),
    (
        ("lập kế hoạch", "kế hoạch học", "lịch học"),
        "Hãy liệt kê việc cần học, ước lượng thời gian cho từng việc và ưu tiên việc gần hạn trước.",
    ),
    (
        ("trì hoãn", "lười học", "không muốn học"),
        "Khi bị trì hoãn, hãy bắt đầu bằng 5 phút đầu tiên của một việc nhỏ thay vì chờ có động lực hoàn hảo.",
    ),
    (("ghi nhớ", "học thuộc", "nhớ lâu"), "Hãy tự trả lời câu hỏi thay vì chỉ đọc lại, rồi ôn cách quãng sau một ngày và vài ngày."),
    (("ghi chép", "ghi chú"), "Hãy ghi ý chính bằng lời của mình và thêm một ví dụ để kiểm tra xem đã hiểu bài chưa."),
    (("ôn thi", "luyện đề"), "Chia nội dung theo chủ đề, làm đề có giới hạn thời gian và xem lại những lỗi mình hay mắc."),
)


def answer_faq(text: str) -> str | None:
    """Return an offline answer when a known study topic appears in *text*."""
    normalized = clean_text(text).lower()
    for keywords, answer in FAQ_TOPICS:
        if any(re.search(r'\b' + re.escape(keyword) + r'\b', normalized) for keyword in keywords):
            return answer
    return None


class KnowledgeResponder(Protocol):
    def answer(self, text: str) -> str | None: ...

class FAQResponder:
    def answer(self, text: str) -> str | None:
        return answer_faq(text)
