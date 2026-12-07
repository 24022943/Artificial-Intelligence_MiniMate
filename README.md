# 🤖 MINIMATE – Thiết Bị Trợ Lý Học Tập Thông Minh Tích Hợp AI & Nhúng

**Học phần:** Trí tuệ nhân tạo (INT3401 12) – Trường Đại học Công nghệ, ĐHQGHN (UET-VNU)  
**Nhóm thực hiện:** Nhóm 10  

## 📖 Giới Thiệu Đề Tài

**MINIMATE** là thiết bị trợ lý học tập để bàn kết hợp giữa xử lý ngôn ngữ tự nhiên tiếng Việt (AI/ML), hệ thống điều phối hội thoại trên máy tính (Backend) và thiết bị phần cứng nhúng tương tác trực tiếp (ESP32-S3 + màn hình biểu cảm OLED/TFT + âm thanh).

Thiết bị hỗ trợ người học quản lý phiên học tập rảnh tay bằng giọng nói tiếng Việt, theo dõi thời gian học, kiểm tra trạng thái, giải đáp câu hỏi mở và phản hồi trực quan qua cả giọng nói (Text-to-Speech) lẫn biểu cảm mắt hoạt họa theo thời gian thực.

## ✨ Tính Năng Chính

- **Nhận dạng giọng nói tiếng Việt (STT):** Server chạy [Qwen3-ASR 1.7B fine-tune ViMD](https://huggingface.co/duclvQ/qwen3-asr-1.7b-vimd-full) trên CUDA hoặc CPU. Trước khi nhận dạng, âm thanh được lọc click (median 9 mẫu) và lọc thông cao 100 Hz để bỏ nhiễu nguồn tần số thấp đo được trên ESP32.
- **Nhận dạng ý định (Intent Classification):** 7 intent: `check_focus_session`, `focus_session_control`, `greeting`, `open_question`, `out_of_scope`, `repeat_response`, `schedule_reminder`. Server có ba model, chọn trên dashboard, mỗi lúc chỉ nạp một model:
  - **RoBERTa v4** (`hf_intent_v4`, ONNX INT8, mặc định): 91,4% trên tập test 256 câu, khoảng 16 ms/câu trên CPU, không dùng ngưỡng.
  - **Joint v3** (`hf_joint_v3`, ONNX INT8): cùng họ RoBERTa, một lần chạy cho ra intent, hành động con (16 loại, ví dụ `reminder_create`, `focus_pause`) và slot BIO (`TASK`, `DATE`, `TIME`…). 90,6% intent trên cùng tập test, khoảng 19 ms/câu.
  - **TF-IDF + Logistic Regression** (`minimate_synthetic_v1`): 87,5% trên cùng tập test, dưới 1 ms/câu, ngưỡng tin cậy **0,40**. Điểm thấp hơn ngưỡng trả về `-1` và thiết bị hỏi lại.
- **Phản hồi bằng giọng nói (TTS):** [Piper](https://github.com/OHF-Voice/piper1-gpl) giọng `vi_VN-vais1000-medium`. Câu trả lời cố định được tổng hợp sẵn lúc khởi động; câu có số liệu (giờ nhắc, thời gian còn lại) tổng hợp khi cần, khoảng 0,1 giây. Trước khi đọc, server viết số, giờ, ngày và ký hiệu thành chữ để giọng đọc luôn giống nhau: `08:30` → "tám giờ ba mươi", `8,5` → "tám phẩy năm", `15/12` → "ngày mười lăm tháng mười hai", `50%` → "năm mươi phần trăm", `thứ 4` → "thứ tư". Âm thanh trả về là PCM 16 kHz, tối đa 15 giây.
- **Phiên tập trung (Focus timer):** Nói "bắt đầu hai mươi lăm phút", "tạm dừng", "tiếp tục", "dừng" hoặc "còn bao lâu". Server đọc thời lượng tiếng Việt từ transcript và gửi lệnh `FOCUS start/pause/resume/stop` cho thiết bị. ESP32 giữ bộ đếm, nên vẫn đếm tiếp khi server khởi động lại. Mặc định 5 phút, tối đa 1 giờ.
- **Lời nhắc (Reminders):** Lưu trong SQLite (`data/minimate.db`) và đọc lại khi đến giờ. Dùng được với cả ba model: Joint v3 cho hành động và nội dung từ slot; RoBERTa v4 và TF-IDF dùng luật từ khóa. Ngày giờ luôn đọc bằng luật cố định theo múi giờ `Asia/Ho_Chi_Minh`, nên model đoán sai cũng không đặt nhầm giờ.
  - Tạo: "Nhắc mình tám giờ tối mai học bài", "Đặt lịch hẹn khám bác sĩ lúc 8 giờ sáng mai", "Một phút sau nhắc tôi uống nước", "Sáu giờ sáng mỗi ngày nhắc tôi tập thể dục". Thiếu giờ hoặc thiếu việc thì thiết bị hỏi lại ("Bạn muốn mình nhắc lúc mấy giờ?") và câu sau bổ sung vào. Trùng việc và giờ thì không lưu lần hai.
  - Xem: "Xem các lời nhắc của tôi", "Ngày mai tôi có lịch gì?" (tối đa 3 lời nhắc, lọc theo ngày nếu có).
  - Xóa: "Xóa lời nhắc học bài" rồi "Đồng ý". Nhiều kết quả thì đọc danh sách đánh số để chọn ("số hai", "tất cả"); "Xóa hết lịch hẹn" xóa tất cả sau khi xác nhận. Lời nhắc lặp lại hỏi bỏ lần tới hay hủy cả lịch. Chưa hỗ trợ sửa lời nhắc.
  - Khi đến giờ, server gửi tiếng chuông cùng câu "Đến giờ rồi. Nhắc bạn: …" tới thiết bị đang rảnh. Thiết bị bận thì thử lại sau 15 giây; quá 10 phút không thiết bị nào nhận thì ghi là bỏ lỡ.
- **Các tác vụ khác:** `repeat_response` phát lại câu trả lời gần nhất. `open_question` hiện chỉ trả lời "Để mình tìm nhé.", chỗ dành cho LLM sau này.
- **Dashboard và trình giả lập:** `http://127.0.0.1:8000/dashboard` lưu 10 bản ghi gần nhất (âm thanh gốc, đã lọc, câu trả lời), transcript, intent, nhật ký thiết bị và ô chọn model intent. `/simulate` giả lập ESP32 bằng micro và loa của laptop, cùng giao thức, có nhận lời nhắc; màn hình giả lập vẫn là bộ mặt cũ 128×64.
- **Biểu cảm trên thiết bị:** Màn hình TFT 320×240 hiển thị 16 biểu cảm theo thiết kế Figma "v6 · Playful" (`minimate_expr_v6.h`). Mỗi biểu cảm là một bộ tham số: hình khối, mắt, miệng, lông mày, má hồng, biểu tượng và hai màu. Firmware tự vẽ: thân bằng các ô ký tự `# X *` tô màu chuyển sắc, mặt màu sẫm, nền là màu pastel của thân.
  - Chuyển biểu cảm mất 300 ms: hình khối biến dạng, màu hòa dần.
  - Mắt chớp mỗi 2,5–5,5 giây, mặt nhấp nhô nhẹ; khi thu âm mắt to dần theo giọng nói; khi phát câu trả lời miệng mở theo độ lớn âm thanh.
  - Theo trạng thái: `IDLE` (nghỉ), `LISTENING` (đang nghe, có thanh tiến độ 5 giây), `PROCESSING` (đang xử lý, cánh hoa xoay), `ERROR` (lỗi, 3 giây).
  - Theo câu trả lời: server gửi tên biểu cảm, ví dụ `GREETING`, `ANSWER`, `CHECK_FOCUS`, `FOCUS_START`, `FOCUS_CANCEL`, `REPEAT`, `REMINDER_SET` (cũng dùng khi lời nhắc đến giờ), `REMINDER_LIST`, `SUCCESS` (đã xóa), `UNCLEAR` (hỏi lại), `UNSUPPORTED` (ngoài phạm vi), `SPEAKING`. Server cũ không gửi thì thiết bị chọn theo intent.
  - Khi có phiên tập trung, màn hình hiện vòng đếm ngược `HH:MM:SS`, nhấp nháy khi tạm dừng và kêu bíp khi hết giờ.

## 🏗️ Kiến Trúc Hệ Thống & Luồng Hoạt Động

ESP32-S3 và máy chạy server nằm cùng mạng Wi-Fi, nói chuyện qua WebSocket `ws://<IP máy chủ>:8000/ws/asr`.

1. **Thu âm (ESP32-S3):** Người dùng nhấn nút và nói (0,4–5 giây). Micro INMP441 thu 16 kHz, thiết bị gửi PCM16 mono qua các frame nhị phân, rồi gửi text `END`.
2. **Lọc âm và STT (server):** Server lọc click, lọc thông cao rồi chạy Qwen3-ASR. Mỗi lần chỉ một bản ghi vào model; các thiết bị khác chờ.
3. **Intent:** Transcript đi qua model intent đang chọn. ID gửi cho ESP32 lấy theo tên nhãn, theo thứ tự enum `IntentId` của firmware, nên đổi model không cần sửa firmware.
4. **Điều phối:** Hội thoại lời nhắc chạy trước (trả lời câu hỏi đang chờ, bổ sung lời nhắc còn thiếu, tạo/xem/xóa). Lệnh phiên tập trung được tách từ transcript và gửi thành frame `FOCUS ...`. Các intent còn lại lấy câu trả lời cố định trong `app/replies.py`.
5. **Phản hồi:** Server gửi `FACE <tên biểu cảm>`, rồi âm thanh TTS (chunk ≤1600 byte), cuối cùng là một frame text chứa ID intent, đánh dấu hết câu trả lời. Thiết bị phát qua MAX98357A và đổi biểu cảm. Lỗi (bản ghi quá ngắn/dài, lỗi model) chỉ trả về `-1`.
6. **Lời nhắc đến giờ:** Server tự gửi `REMIND <id>`, âm thanh, rồi `REMIND END` khi thiết bị rảnh; thiết bị trả lời `REMIND OK <id>` hoặc `REMIND BUSY <id>`.

Sau khi kết nối, thiết bị báo khả năng bằng `CAP focus`, `CAP remind` và `CAP face`. Server chỉ gửi các frame `FOCUS`, `REMIND` và `FACE` cho thiết bị đã báo, nên firmware cũ vẫn chạy được.

Đo ngày 2026-12-07 trên WSL không GPU (CPU BF16), câu lệnh 1,4–3 giây: từ `END` đến byte trả lời cuối mất 1,6–2,7 giây, gần như toàn bộ là ASR.

## 🛠️ Công Nghệ & Phần Cứng Sử Dụng

| Phân hệ | Công nghệ / Thiết bị | Vai trò trong dự án |
| :--- | :--- | :--- |
| **AI / Machine Learning** | Python, Scikit-learn, Pandas, NumPy, ONNX Runtime | Dataset tiếng Việt, `TF-IDF + LR/SVM`, RoBERTa v4 và Joint v3 ONNX INT8, đánh giá `Precision`, `Recall`, `Macro-F1`, `Confusion Matrix` |
| **Backend & Voice** | Python 3.12, FastAPI, Uvicorn, WebSocket, PyTorch, Qwen3-ASR, Piper TTS, SQLite | Nhận âm thanh, STT, intent, lời nhắc, phiên tập trung, TTS, dashboard và trình giả lập |
| **Vi điều khiển & Firmware** | C/C++ (Arduino, ESP32 core 3.x), ESP32-S3 DevKitC-1 N16R8 (8 MB PSRAM) | Nút nhấn, thu/phát âm thanh I2S, state machine, WebSocket, gửi log về server |
| **Linh kiện ngoại vi & UI** | Micro INMP441, ampli MAX98357A + loa 4–8 Ω, màn hình TFT ST7789 2.0" 240×320 (SPI), nút nhấn | Giao tiếp âm thanh và hiển thị biểu cảm |

## 📂 Cấu trúc mã và các phiên bản

| Vị trí | Nội dung |
| --- | --- |
| `experiments/minimate_synthetic_v1/` | CSV nguồn, split, mã training/eval, model LR/SVM và bảng validation |
| `minimate-server/` | Submodule [gawgua/minimate-server](https://github.com/gawgua/minimate-server): FastAPI/WebSocket, Qwen3-ASR, RoBERTa v4, Joint v3 và TF-IDF + LR, lời nhắc SQLite, Piper TTS, focus timer, dashboard, trình giả lập |
| `minimate-esp/` | Submodule [gawgua/minimate-esp32s3-client](https://github.com/gawgua/minimate-esp32s3-client): firmware ESP32-S3, micro, màn hình biểu cảm v6, nút bấm, loa, phát lời nhắc |
| `requirements.txt` | Môi trường mặc định cho thực nghiệm LR/SVM |
| Nhánh `hiep` | Bản Joint v3 độc lập, ASR Zipformer + NLU ONNX INT8 + TTS Piper |

Joint v3 nằm trên nhánh `hiep`, commit `b358f7217862c0069a58e0e55d225c84a3f445a1`. Model RoBERTa v4 và Joint v3 mà server dùng lấy từ [Hiepnguyen17/TTNT_MINIMATE](https://github.com/Hiepnguyen17/TTNT_MINIMATE/tree/68a89c79660032454fff27b9f9bb01cbddeaf444), commit `68a89c7`. Bảng lời nhắc và hội thoại lời nhắc trên server dựa theo `reminder_storage.py` và `task_manager.py` trong repo đó. Mỗi phiên bản có README và requirements riêng. Cài vào môi trường ảo riêng cho từng phiên bản.

## 🚀 Cài đặt và chạy

### 1. Tải repo chính và hai submodule

```bash
git clone --recurse-submodules https://github.com/24022943/Artificial-Intelligence_MiniMate.git
cd Artificial-Intelligence_MiniMate
```

Với bản đã clone, lấy submodule bằng `git submodule update --init --recursive`.

### 2. Mặc định ở thư mục gốc — huấn luyện LR/SVM

Dùng Python >=3.12. Thực nghiệm đã chạy với Python 3.14.5 trên Windows. Các phiên bản thư viện được khóa trong `experiments/minimate_synthetic_v1/requirements.txt`; requirements ở gốc dẫn tới tệp này.

Windows PowerShell, chạy từ gốc repo.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe experiments/minimate_synthetic_v1/src/run_training.py
```

Linux/macOS, chạy từ gốc repo.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python experiments/minimate_synthetic_v1/src/run_training.py
```

Lệnh này tái tạo baseline và 12 cấu hình, chọn ngưỡng trên validation và xuất báo cáo vào thư mục thực nghiệm. Ngưỡng đã lưu là **0,40**, model LR là `lr_word_C2`, SVM đối chứng là `svm_word_C1`. Dữ liệu gồm 1.796 câu tổng hợp có trạng thái `synthetic_unreviewed`, cùng bảng thay đổi 104 nhãn pause/resume theo phạm vi đã chốt. Tập test dành cho đánh giá cuối.

Mã, số liệu và hạn chế của thực nghiệm được trình bày trong [README LR/SVM](experiments/minimate_synthetic_v1/README.md).

### 3. Server và ESP32

Server dùng Python 3.12 và môi trường riêng trong `minimate-server`. Với NVIDIA GPU, cài PyTorch tương thích driver theo [hướng dẫn server](minimate-server/README.md) trước khi cài requirements. Không có GPU thì server chạy trên CPU; đặt `MODEL_DEVICE=cpu` và `MODEL_DTYPE=bf16` trong `.env` để giảm một nửa bộ nhớ của Qwen.

Windows PowerShell, từ gốc repo:

```powershell
cd minimate-server
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
.\.venv\Scripts\python.exe server.py
```

Linux/macOS:

```bash
cd minimate-server
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
cp .env.example .env
.venv/bin/python server.py
```

Lần chạy đầu tải Qwen3-ASR vào cache Hugging Face, RoBERTa v4 (khoảng 105 MB, kiểm tra SHA-256) vào `models/hf_intent_v4` và giọng Piper (61 MB). Joint v3 (khoảng 105 MB) chỉ tải khi được chọn, vào `models/hf_joint_v3`. Các lần sau chạy được không cần mạng. Lời nhắc lưu trong `minimate-server/data/minimate.db`; đổi bằng `DB_PATH`, múi giờ bằng `TIMEZONE`. Model TF-IDF + LR đã có sẵn trong `minimate-server/models/minimate_synthetic_v1`, trùng với `experiments/minimate_synthetic_v1/artifacts/intent_pipeline.joblib`, nên không cần sao chép. Muốn khởi động bằng model khác, đặt `INTENT_DEFAULT_MODEL=joint_v3` hoặc `tfidf_lr` trong `.env`, hoặc đổi model trên dashboard khi server đang chạy.

Khi `http://127.0.0.1:8000/ready` trả về 200, mở `http://127.0.0.1:8000/dashboard` để nghe bản ghi và xem transcript, hoặc `http://127.0.0.1:8000/simulate` để thử không cần bo mạch. Cả hai chỉ mở được trên chính máy chạy server.

Firmware, sơ đồ chân và thư viện Arduino nằm trong [hướng dẫn ESP32](minimate-esp/README.md). Mở `minimate-esp/minimate-esp32s3-client.ino`, tạo `config.h` từ `config.example.h`, điền Wi-Fi 2.4 GHz và IP LAN của máy chạy server vào `ASR_HOST`. Mở cổng 8000 trên tường lửa của máy chủ để ESP32 kết nối được. Bo mạch cần nguồn 5 V ổn định (cục sạc ≥ 2 A); chỉ cắm cổng USB-UART thì bo có thể reset liên tục khi Wi-Fi và màn hình chạy (lý do reset `crash`, `watchdog`). Chọn Partition Scheme **16M Flash (3MB APP/9.9MB FATFS)** khi nạp firmware.

### 4. Bản offline Joint v3

Clone nhánh `hiep` vào thư mục riêng để dùng model ONNX và requirements đi kèm.

```powershell
git clone --single-branch --branch hiep https://github.com/24022943/Artificial-Intelligence_MiniMate.git MiniMate_Joint_v3
cd MiniMate_Joint_v3
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\run_minimate.ps1
```

Nhánh này có `src/minimate/`, `models/`, `tests/` và `reports/`. ASR dùng Zipformer, NLU dùng Joint v3, TTS dùng Piper. Xem [README Joint v3](https://github.com/24022943/Artificial-Intelligence_MiniMate/blob/hiep/README.md) để kiểm tra yêu cầu nền tảng và các tùy chọn chạy.

### 5. Dữ liệu kiểm thử âm thanh và tệp cục bộ

Giữ âm thanh dùng cho RQ2 tại `data/asr_test/`, hoặc `tests/data/audio/`, với bảng ánh xạ bản ghi, người nói, transcript chuẩn, transcript ASR và nhãn. `.gitignore` ở gốc cho phép theo dõi WAV/MP3/OGG/FLAC trong hai thư mục này. Khi có bản ghi để nộp, kiểm tra bằng `git status` trước commit.

Để đo WER/CER và độ trễ trên các file WAV 16 kHz mono, dùng `scripts/benchmark.py` của server (xem [hướng dẫn server](minimate-server/README.md#wav-client-and-benchmark)).

Các bản ghi tạm, âm thanh TTS, cache, môi trường ảo và thông tin kết nối cục bộ được bỏ qua. `.env.example`, `config.example.h`, dataset, báo cáo và model trong thư mục thực nghiệm được theo dõi. Git áp dụng `.gitignore` của từng submodule cho tệp trong repo con.

## 📊 Chỉ Số Đánh Giá Hệ Thống

- **Đánh giá mô hình phân loại Intent** (tập test 256 câu của nhóm):

  | Model | Độ chính xác | Thời gian/câu (CPU) | Ngưỡng |
  | --- | --- | --- | --- |
  | RoBERTa v4 ONNX INT8 | 91,4% | ~16 ms | Không |
  | Joint v3 ONNX INT8 | 90,6% | ~19 ms | Không |
  | TF-IDF + LR | 87,5% (trước ngưỡng) | <1 ms | 0,40 |

  Các model Transformer đã thấy một phần câu test khi huấn luyện nên điểm của chúng là cận trên. Phần lớn lỗi của RoBERTa v4 là khác biệt cách gán nhãn: tập test gán "tiếp tục", "hủy" và lời chào có nhắc việc học là `out_of_scope`, còn RoBERTa v4 gán `focus_session_control` và `greeting`. Ngoài ra còn đánh giá `Precision`, `Recall`, `Macro-F1`, `Confusion Matrix` và hiệu quả của ngưỡng làm rõ trên câu lệnh nhiễu từ STT.
- **Đánh giá ASR:** WER/CER trên bản ghi thật bằng `scripts/benchmark.py --references`.
- **Hiệu năng & trải nghiệm thiết bị:**
  - Độ trễ từ `END` đến hết câu trả lời: 1,6–2,7 giây trên CPU, gần như toàn bộ là ASR.
  - Vẽ biểu cảm: cả màn hình khoảng 170 ms (khi đổi biểu cảm), riêng vùng mặt khoảng 50 ms (chớp mắt, nhấp nhô, miệng nói), tức khoảng 15 khung hình/giây.
  - Độ ổn định khi hoạt động liên tục.

## 👥 Thành Viên Nhóm 10 & Phân Công Trách Nhiệm

| STT | Họ và tên | Mã SV / GitHub | Vai trò chính | Sản phẩm bàn giao trọng tâm |
| :---: | :--- | :--- | :--- | :--- |
| 1 | **Phạm Thị Ngọc Anh** *(Trưởng nhóm)* | `24022943` | AI/ML, Dataset & Quản lý tích hợp phần mềm | Dataset tiếng Việt & hướng dẫn gán nhãn, Keyword Baseline, Model `TF-IDF + LR/SVM`, Báo cáo đánh giá ML, Cấu trúc Git |
| 2 | **Nguyễn Ngọc Hiệp** | `23021545` | Backend, Quản lý tác vụ, Hội thoại & STT/TTS | Chương trình xử lý chính, Intent API, Task Manager (6 tác vụ), Module hội thoại mở, tích hợp STT/TTS, Công cụ ghi log |
| 3 | **Nguyễn Quốc Đạt** | `24022961` | Phần cứng, Firmware ESP32-S3 & Giao tiếp | Sơ đồ mạch, Danh sách linh kiện (BOM), Firmware C/C++ (6 trạng thái & nút nhấn), Giao thức ESP32 ↔ PC, Prototype phần cứng |
| 4 | **Nguyễn Ngọc Khôi Nguyên** | `24020254` | Embedded UI, Biểu cảm hoạt họa & UX | Code giao diện OLED/TFT, Bộ biểu cảm theo trạng thái, State Machine biểu cảm, Tài liệu mapping trạng thái → biểu cảm |

## Thực nghiệm TF-IDF + Logistic Regression và SVM

Mã huấn luyện, CSV nguồn, các tập chia, hai model đã lưu và bảng validation nằm trong [experiments/minimate_synthetic_v1](experiments/minimate_synthetic_v1/README.md). Bộ này dùng 1.796 câu tổng hợp, ngưỡng LR 0,40 được chọn trên validation. Trạng thái rà soát nguồn và các thay đổi nhãn được ghi trong gói. Xem README của thực nghiệm để cài đặt, chạy lại và lấy hai file model/config cho server.
