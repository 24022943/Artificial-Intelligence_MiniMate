# MINIMATE — Tóm tắt Kỹ thuật & Kết quả Đánh giá (Bản dùng cho Slide)

> Tài liệu này được chia sẵn bố cục theo từng slide (ngăn cách bằng `---`), có thể dán trực tiếp vào **PowerPoint / Google Slides / Canva / Gamma / Marp**. Toàn bộ số liệu đều trích từ thực nghiệm thực tế trên máy CPU offline 

---

## Slide 1: Tổng quan MINIMATE (Bản `hf_joint_v3`)
- **Bài toán**: Trợ lý giọng nói tiếng Việt hỗ trợ học tập (quản lý phiên tập trung, tạo/xem/xóa lời nhắc lịch, hỏi đáp phương pháp học) hoạt động **100% Offline trên CPU**.
- **Yêu cầu cốt lõi**:
  - Không phụ thuộc API đám mây, bảo mật dữ liệu cục bộ (SQLite + JSONL).
  - Hiểu ngôn ngữ tự nhiên tiếng Việt (kể cả lỗi ASR nhẹ, đảo ngữ, số nói tắt *"hai năm phút"*).
  - An toàn tuyệt đối với dữ liệu người dùng (không xóa nhầm, không lưu ngày giờ sai/quá khứ).
- **Cấu hình gọn nhẹ bản phát hành `minimate_joint_v3`** (~500 MB toàn bộ model):
  - **ASR**: `Zipformer-30M-RNNT INT8` + Hotwords (`sherpa-onnx`, ~30 MB)
  - **NLU**: `hf_joint_v3` — Model **RoBERTa 3 đầu** (`Intent` + `Sub-Action` + `Slot BIO`, ~404 MB)
  - **TTS**: `Piper vi_VN-vais1000-medium ONNX` (`piper-tts`, ~63 MB)

---

## Slide 2: Kiến trúc Pipeline End-to-End (100% Offline CPU)

```mermaid
flowchart LR
    A["Micro PC / WAV\n16 kHz Mono PCM\n(High-pass 80Hz + Gain)"] --> B["ASR\nZipformer-30M INT8\n+ Hotwords + Chuẩn hóa"]
    B --> C["NLU 3 Đầu (hf_joint_v3)\n1 Encoder RoBERTa chung\n• 7 Intent\n• 16 Sub-Action\n• 7 Slot BIO"]
    C --> D["Slot Normalizer\nQuy đổi ngày/giờ/buổi\n+ Kiểm tra hợp lệ"]
    D --> E["TaskManager\nState Machine + 2 Lớp An Toàn\n+ SQLite & Scheduler"]
    E --> F["TTS & Web UI\nPiper ONNX CPU (Cache)\n+ Live Inspector WebSocket"]
```

- **Tách vai trò chuẩn công nghiệp**:
  - **AI (`Zipformer` + `hf_joint_v3` + `Piper`)**: Nghe tiếng nói, hiểu ý định, hành động con, khoanh vùng thực thể và tổng hợp giọng nói.
  - **Code (`Slot Normalizer` + `TaskManager`)**: Quy đổi lịch dương/24h chính xác, kiểm tra mâu thuẫn, khóa an toàn và lưu SQLite.

---

## Slide 3: Kiến trúc Model NLU 3 Đầu (`hf_joint_v3`)
- **Backbone**: 1 encoder `RoBERTa` tiếng Việt duy nhất (12 tầng, `hidden_size=768`, `vocab=20,481`, `XLMRobertaTokenizerFast`, `max_length=64`) → **không tăng thêm RAM** so với bản phân loại đơn.
- **3 đầu ra dự đoán đồng thời trong 1 lần suy luận**:
  1. **`intent_head` (7 lớp)**: `greeting`, `focus_session_control`, `check_focus_session`, `schedule_reminder`, `repeat_response`, `open_question`, `out_of_scope`.
  2. **`sub_action_head` (16 hành động con)**:
     - `schedule_reminder`: `reminder_create` · `reminder_lookup` · `reminder_delete`
     - `focus_session_control`: `focus_start` · `focus_pause` · `focus_resume` · `focus_cancel`
     - `check_focus_session`: `check_remaining` · `check_elapsed` · `check_status`
     - `greeting`: `greeting_hello` · `greeting_bye`
     - `out_of_scope`: `oos_unsupported` · `oos_clarification`
     - `repeat_response`: `repeat_last` · `open_question`: `faq_question`
  3. **`slot_classifier` (15 nhãn BIO cho 7 thực thể)**: `TASK`, `DATE`, `TIME`, `PERIOD`, `RELATIVE`, `DURATION`, `REPEAT`.

---

## Slide 4: Ví dụ Thực tế Đầu ra của Model 3 Đầu

| Câu đầu vào (từ ASR) | Intent | Sub-Action | Slots trích xuất | Kết quả thực thi |
|---|---|---|---|---|
| *"chín giờ tối nay tôi phải đi học bạn nhớ nhắc tôi"* | `schedule_reminder` (96.5%) | `reminder_create` | `TIME: chín giờ` · `PERIOD: tối` · `DATE: nay` · `TASK: đi học` | Lưu lời nhắc **`đi học`** lúc `21:00` *(không dính chữ `"phải"`, `"bạn"`)* |
| *"ngày mai tôi có lịch trình gì"* | `schedule_reminder` (97.3%) | `reminder_lookup` | `DATE: ngày mai` | Liệt kê lịch ngày mai *(kể cả khi đang có `pending_reminder`)* |
| *"chắc tôi học bài lúc một giờ đêm mai"* *(ASR lệch `nhắc→chắc`)* | `schedule_reminder` (95.6%) | `reminder_create` | `TASK: học bài` · `TIME: một giờ` · `PERIOD: đêm` · `DATE: mai` | Hỏi xác nhận lưu **`học bài`** lúc `01:00` ngày mai |
| *"canh giúp mình hai mươi phút ôn bài nhé"* | `focus_session_control` (96.4%) | `focus_start` | `DURATION: hai mươi phút` · `TASK: ôn bài` | Bắt đầu phiên học **20 phút** |
| *"một phút sau nhắc tôi uống nước"* | `schedule_reminder` (97.1%) | `reminder_create` | `RELATIVE: một phút sau` · `TASK: uống nước` | Lưu lời nhắc **`uống nước`** sau 1 phút |

---

## Slide 5: Quy trình Làm sạch Dữ liệu & Huấn luyện (Data-Centric AI)
- **Từ dữ liệu gốc đến bộ dữ liệu 3 đầu LLM-Gold (`minimate_joint_v3.jsonl`)**:
  - Tổng cộng **3.866 câu** (`Train: 3.147` · `Validation: 352` · `Held-out Test: 367`), cộng thêm **2 tập kiểm thử độc lập**: `Curated Test (30 câu mới)` và `Adversarial Test (30 câu bẫy)`.
  - **Kiểm định chống rò rỉ dữ liệu (Zero Leakage)**: `0` câu trùng lặp giữa `Train` với `Validation`, `Test 367`, `Curated 30`, và `Adversarial 30`.
  - **Nâng cấp chất lượng nhãn**:
    - Làm sạch nhãn lỗi từ dataset gốc + bổ sung 128 mẫu *hard-negative* (bẫy từ khóa chéo giữa các intent).
    - **LLM Gold Annotation**: toàn bộ `1.282` câu có slot (`schedule_reminder` + `focus_session_control`) và `2.830` câu đa hành động được gán nhãn ngữ nghĩa chuẩn BIO & Sub-Action, loại bỏ lỗi cắt cụt biên của regex.
- **Chiến lược huấn luyện trên GPU (Colab T4)**:
  - **ASR Augmentation (35%)**: chuyển chữ thường + bỏ dấu câu (giữ nguyên dấu tiếng Việt và căn chỉnh `word_ids`) để khớp đầu ra Zipformer.
  - **2 giai đoạn + Differential LR**: Warmup riêng đầu mới (đóng băng encoder) → Fine-tune chung toàn mạng với **Class-Weighted Slot Loss** (`O = 0.35`, `B-/I-* = 1.0`) và Cosine LR.

---

## Slide 6: Tiến hóa Điểm số qua Các Phiên bản (Model Benchmark)

| Phiên bản | Kiến trúc | Held-out Test (367)<br>Intent Acc | Held-out Test (367)<br>Sub-Action Acc / F1 | Held-out Test (367)<br>Slot Micro-F1 | Adversarial 30<br>(Câu bẫy khó) |
|---|---|---:|---:|---:|---:|
| **Origin** *(trước lọc)* | 1 đầu (Intent) | `79.8%` | — | — | — |
| **`hf_intent_v3`** | 1 đầu (lọc sạch) | `96.7%` | — | — | `46.7%` (14/30) |
| **`hf_intent_v4`** | 1 đầu (+ hard neg) | `97.3%` | — | — | `76.7%` (23/30) |
| **`hf_joint_v1`** | 2 đầu *(slot regex)* | `97.3%` | — | `70.25%` *(TASK 47.6%)* | `86.7%` (26/30) |
| **`hf_joint_v2`** | 2 đầu *(LLM Gold)* | **`97.55%`** | — | **`91.33%`** *(TASK 89.3%)* | `93.3%` (28/30) |
| **`hf_joint_v3`** *(chốt)* | **3 đầu *(LLM Gold)*** | **`97.00%`** | **`97.28%` / `95.51%`** | **`90.15%`** | **`96.7%` (29/30)** |

- **Điểm nhấn nghiên cứu**:
  - Chuyển từ nhãn slot tự động (`v1`) sang nhãn ngữ nghĩa **LLM Gold (`v2/v3`)** giúp `Slot Micro-F1` tăng **+20–21%**, riêng **`TASK F1` tăng từ `47.6%` → `89.3%` (+41.7%)**.
  - **Adversarial 30** (các câu bẫy chéo intent) tăng liên tục từ **`46.7%` → `96.7%` (+50%)**.

---

## Slide 7: Chi tiết Slot F1 theo Từng Thực thể (`hf_joint_v3`)

| Thực thể | Held-out Test (367) — F1 | Curated Test (30 câu mới) — F1 | Vai trò |
|---|---:|---:|---|
| **`TIME`** | **`98.80%`** *(Recall 100%)* | `61.54%` *(dạng chữ tắt)* | Giờ đồng hồ (`9 giờ`, `8h45`, `7 giờ rưỡi`) |
| **`RELATIVE`** | **`100.0%`** | **`100.0%`** | Mốc tương đối (`sau 30 phút`, `một phút sau`) |
| **`DURATION`** | **`92.31%`** | **`85.71%`** *(Recall 100%)* | Thời lượng phiên học (`25 phút`, `nửa tiếng`) |
| **`DATE`** | **`89.29%`** *(Recall 98%)* | **`80.00%`** | Ngày dương / tương đối (`ngày mai`, `15/12`, `thứ 2`) |
| **`PERIOD`** | **`88.10%`** *(Recall 100%)* | **`83.33%`** *(Recall 100%)* | 5 buổi trong ngày (`sáng/trưa/chiều/tối/đêm`) |
| **`TASK`** | **`87.06%`** | **`100.0%`** *(11/11)* | Nội dung việc cần nhắc / chủ đề ôn tập |
| **`REPEAT`** | *(0 mẫu trong test 367)* | **`100.0%`** | Lịch lặp (`mỗi ngày`, `thứ hai hàng tuần`) |
| **Tổng (Micro-F1)** | **`90.15%`** | **`84.62%`** *(Intent & SubAct `96.7%`)* | |

---

## Slide 8: Kết quả Kiểm thử Thực tế với Giọng Nói Người Thật (119 Câu Thuần Việt)
- Quy trình kiểm thử: Người dùng nói trực tiếp qua micro PC → **`Zipformer-30M INT8`** → **`NLU`** → **`TaskManager`** (đã lọc 7 câu chứa từ tiếng Anh ngoài từ điển ASR, giữ tên trợ lý `MINIMATE`).

| Chỉ tiêu (119 câu ASR giọng thật) | `hf_intent_v4` (Cũ) | `hf_joint_v1` | `hf_joint_v2` | **`hf_joint_v3` (3 đầu)** |
|---|---:|---:|---:|---:|
| **ASR khớp** (`Zipformer-30M INT8`) | `88.2%` (105/119) | `88.2%` | `88.2%` | **`88.2%` (105/119)** |
| **`predicted_intent` khớp (Model gốc)** | `88.2%` (105/119) | `93.3%` (111/119) | `94.1%` (112/119) | **`95.8%` (114/119)** *(+7.6%)* |
| — *Riêng nhóm bẫy `out_of_scope` (20 câu)* | `55.0%` (11/20) | `80.0%` (16/20) | `80.0%` (16/20) | **`90.0%` (18/20)** *(+35.0%)* |
| **`Intent hiệu lực` khớp** *(sau Guard)* | `95.8%` (114/119) | `95.0%` (113/119) | `96.6%` (115/119) | **`96.6%` (115/119)** |
| **`Action` khớp** | `95.0%` (113/119) | `93.3%` (111/119) | `95.8%` (114/119) | **`95.8%` (114/119)** |
| **E2E (`ASR + Intent HL + Action`)** | `87.4%` (104/119) | `85.7%` (102/119) | `88.2%` (105/119) | **`88.2%` (105/119)** |
| **Đạt cả 4 (`ASR + Pred + HL + Action`)** | `80.7%` (96/119) | `84.0%` (100/119) | `85.7%` (102/119) | **`87.4%` (104/119)** *(+6.7%)* |

- **Kết luận thực nghiệm**:
  - Trên **105 câu ASR nghe đúng**, `hf_joint_v3 + TaskManager` đạt **100% (`105/105`) đúng Action** và **`98.1%` (`103/105`) đúng ngay tại model gốc**.
  - Cả **5/119 ca sai Action duy nhất** đều đến từ ASR nghe méo âm nặng (`Dừng học → dương ngọc`, `Nhắc lại → viết lại câu chuyện / ngắt lại`, `chưa → chữa`, `ôn bài → ôm bài`).

---

## Slide 9: Cơ chế An toàn & Kiểm tra Hợp lệ (Safety-by-Design)
Dù dùng AI 3 đầu, hệ thống vẫn giữ **2 lớp an toàn cứng bằng code** + **kiểm tra thời gian thực**:
1. **Lớp Chặn Phủ định & Ngoài phạm vi (`Negation & Domain Guard`)**:
   - Chặn tuyệt đối lệnh phủ định (*"đừng nhắc tôi..."*, *"đừng xóa..."*, *"đừng tạm dừng..."*).
   - Chặn câu ghép 2 lệnh (*multi-intent*) và các yêu cầu ngoài phạm vi (điều khiển thiết bị, file, app, thời tiết, giờ hiện tại, bản đồ).
2. **Lớp Xác nhận Hành động Nhạy cảm (`Confirmation Guard`)**:
   - **Không bao giờ xóa lời nhắc trong 1 lượt**: luôn hiển thị danh sách (hỗ trợ chọn 1 mục, nhiều mục *"số một và số hai"*, hoặc *"tất cả"*) và bắt buộc xác nhận `"đồng ý / có"` trước khi xóa khỏi SQLite.
   - Hỏi xác nhận trước khi lưu lời nhắc nếu câu nói không có động từ tạo tường minh.
3. **Kiểm tra Hợp lệ Thời gian (`day_periods` & `slot_normalizer`)**:
   - 5 buổi tiếng Việt chuẩn (`sáng 1–10h`, `trưa 11–13h`, `chiều 13–18h`, `tối 18–22h`, `đêm 22–3h`).
   - Từ chối ngày không tồn tại (`31/2`), giờ sai buổi (`11 giờ sáng`), mâu thuẫn 2 buổi (`sáng mai lúc 8 giờ tối`), nhiều mốc giờ trong 1 câu, và thời điểm đã trôi qua (`1 giờ đêm nay` khi đã quá 01:00).

---

## Slide 10: Lựa chọn ASR & TTS cho Bản Phát hành Nhẹ trên CPU
- **So sánh thực nghiệm ASR trên giọng thu micro thật của người dùng**:
  - `Zipformer-30M INT8 + Hotwords`: **~40–60 ms/câu**, ~30 MB, **5/5 câu nói rõ đều đúng** (thắng hoàn toàn ở lệnh ngắn 1–1.5s).
  - `PhoWhisper-base INT8`: ~830 ms/câu, dễ bị ảo giác (*hallucination*) trên lệnh ngắn 1 giây do kiến trúc đệm 30s của Whisper.
  - → **Chốt dùng `Zipformer-30M INT8 + Hotwords`**.
- **TTS Offline CPU**:
  - Chuyển sang **`Piper vi_VN-vais1000-medium ONNX`** (~63 MB, bỏ `VieNeu-v3-turbo` nặng hơn) + bộ nhớ đệm WAV (`WaveCache`), tự chuẩn hóa giờ/ngày (`09:00` → *"9 giờ"*, `04/12` → *"4 tháng 12"*) và `MINIMATE` → *"mi ni mết"*.
- **Hiệu năng tổng thể trên CPU **:
  - ASR: **~40–60 ms** · NLU 3 đầu (`hf_joint_v3`): **~80–150 ms** · `TaskManager` + SQLite: **< 5 ms** · TTS Piper: **~100–250 ms** (hoặc **< 10 ms** khi trúng cache).

---

## Slide 11: Hạn chế Hiện tại & Hướng Phát triển
- **Hạn chế còn tồn tại**:
  1. **ASR (`Zipformer-30M INT8`) là nút thắt lớn nhất**: còn nhầm ở một số lệnh siêu ngắn 2 âm tiết (`Dừng học`, `Nhắc lại`) và từ mượn tiếng Anh ngoài từ điển (`Pomodoro`, `camera`, `file`, `video`).
  2. **Model NLU vẫn chạy FP32 (~404 MB)**: có thể nén sang ONNX INT8 để giảm ~4 lần dung lượng (~100 MB) và tăng tốc 2–3 lần trên CPU.
  3. **Chưa hỗ trợ**: sửa lời nhắc (*update*), thay đổi thời lượng phiên đang chạy, hỏi đáp kiến thức mở ngoài 8 chủ đề FAQ, và gọi rảnh tay (*wake-word* + *auto-VAD*).
- **Hướng phát triển tiếp theo**:
  - Thêm lọc xung click + đệm khoảng lặng 0.25s đầu/cuối khi thu âm micro để nâng ASR câu ngắn lên >93%.
  - Nén `hf_joint_v3` sang **ONNX Runtime INT8** cho thiết bị biên (Raspberry Pi / Mini PC).
  - Mở rộng kho FAQ bằng tìm kiếm ngữ nghĩa nhẹ (*lightweight sentence embeddings*) và thêm *wake-word* `"MINIMATE ơi"`.
