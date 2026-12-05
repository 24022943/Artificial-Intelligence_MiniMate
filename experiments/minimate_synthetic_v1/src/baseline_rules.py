"""Baseline luật/từ khóa. Thứ tự luật quan trọng: luật đứng trước thắng."""
import re
from common import normalize

RULES = [
    # hành động chưa hỗ trợ / phủ định -> ngoài phạm vi
    ("out_of_scope", r"\b(đừng|không cần|chưa cần)\b.*\b(hủy|bắt đầu|học)\b"),
    ("out_of_scope", r"\b(tạm dừng|dừng lại|tiếp tục phiên|thêm \d+ phút|xóa (lịch|lời nhắc)|sửa (lịch|lời nhắc)|hằng ngày|mỗi ngày|gọi điện|mở camera|mua hàng|đặt hàng)\b"),
    ("repeat_response", r"\b(nói lại|lặp lại|nhắc lại (câu|phản hồi)|vừa nói gì|chưa nghe rõ|nghe lại)\b"),
    ("open_question", r"\b(lịch sử|là gì|giải thích|tại sao|vì sao|thế nào|như thế nào|làm sao)\b"),
    ("schedule_reminder", r"\b(nhắc (mình|tôi|em)|lời nhắc|hôm nay có lịch|mai có lịch|xem lịch|lịch (học|hôm nay|ngày mai|của)|việc gì cần nhớ|deadline)\b"),
    ("check_focus_session", r"\b(còn (bao lâu|mấy phút|\d+ phút)|đang chạy|trạng thái|đã bắt đầu chưa)\b"),
    ("focus_session_control", r"\b(hủy|kết thúc|bắt đầu|tập trung|học .*\d+ (phút|giờ|tiếng)|học (một|1) (giờ|tiếng))\b"),
    ("greeting", r"\b(xin chào|chào|cảm ơn|tạm biệt|mini ?mate ơi)\b"),
]


def predict_one(text: str) -> str:
    t = normalize(text)
    for label, pat in RULES:
        if re.search(pat, t):
            return label
    return "out_of_scope"


def predict(texts):
    return [predict_one(t) for t in texts]
