# 🤖 MINIMATE – Thiết Bị Trợ Lý Học Tập Thông Minh Tích Hợp AI & Nhúng

**Học phần:** Trí tuệ nhân tạo (INT3401 12) – Trường Đại học Công nghệ, ĐHQGHN (UET-VNU)  
**Nhóm thực hiện:** Nhóm 10  

## 📖 Giới Thiệu Đề Tài

**MINIMATE** là thiết bị trợ lý học tập để bàn kết hợp giữa xử lý ngôn ngữ tự nhiên tiếng Việt (AI/ML), hệ thống điều phối hội thoại trên máy tính (Backend) và thiết bị phần cứng nhúng tương tác trực tiếp (ESP32-S3 + màn hình biểu cảm OLED/TFT + âm thanh).

Thiết bị hỗ trợ người học quản lý phiên học tập rảnh tay bằng giọng nói tiếng Việt, theo dõi thời gian học, kiểm tra trạng thái, giải đáp câu hỏi mở và phản hồi trực quan qua cả giọng nói (Text-to-Speech) lẫn biểu cảm mắt hoạt họa theo thời gian thực.

## ✨ Tính Năng Chính

- **Nhận dạng ý định (Intent Classification) tiếng Việt:** Phân loại câu lệnh người dùng bằng mô hình học máy (`TF-IDF` kết hợp `Logistic Regression` / `SVM`) đối sánh với `Keyword Baseline`, có cơ chế kiểm soát ngưỡng tin cậy (*Clarification Threshold*) để hỏi lại khi câu lệnh mơ hồ hoặc thiếu thông tin.
- **Quản lý phiên học & Điều phối tác vụ:**
  1. **Bắt đầu phiên học:** Khởi tạo bộ đếm thời gian học tập theo yêu cầu.
  2. **Hủy phiên học:** Dừng hoặc kết thúc sớm phiên học hiện tại.
  3. **Hỏi thời gian còn lại:** Thông báo thời lượng còn lại của phiên học đang diễn ra.
  4. **Hỏi trạng thái:** Báo cáo trạng thái hoạt động hiện tại của hệ thống và phiên học.
  5. **Nhắc lại phản hồi:** Phát lại câu trả lời gần nhất của thiết bị.
  6. **Hội thoại mở:** Chuyển các câu hỏi kiến thức hoặc trò chuyện ngoài tác vụ cố định sang module hội thoại mở.
  7. **Lời nhắc:** Tạo và tra cứu lời nhắc theo chức năng của từng phiên bản backend.
- **Tương tác giọng nói hai chiều (STT & TTS):** Chuyển đổi giọng nói tiếng Việt từ microphone sang văn bản (*Speech-to-Text*) và tổng hợp giọng nói phản hồi tự nhiên (*Text-to-Speech*).
- **Tương tác phần cứng và biểu cảm:** Firmware đồng bộ màn hình với trạng thái xử lý. Phạm vi thiết kế gồm ba animation chính là lắng nghe, xử lý và trả lời; các trạng thái nghỉ, làm rõ và lỗi có thể dùng biểu cảm tĩnh. Sáu trạng thái logic gồm:
  - `Idle` (Nghỉ)
  - `Listening` (Đang nghe)
  - `Processing` (Đang xử lý)
  - `Speaking` (Đang trả lời)
  - `Clarification` (Chờ làm rõ / Xác nhận)
  - `Error` (Lỗi kết nối / Hệ thống)

## 🏗️ Kiến Trúc Hệ Thống & Luồng Hoạt Động

Hệ thống MINIMATE hoạt động theo pipeline khép kín từ phần cứng đầu cuối đến mô hình AI và quay lại thiết bị:

1. **Thu nhận tín hiệu (Hardware Input):** Người dùng nhấn nút trên thiết bị ESP32-S3 và nói vào microphone; thiết bị chuyển sang trạng thái `Listening` (màn hình hiển thị biểu cảm *Đang nghe*).
2. **Chuyển đổi giọng nói (STT):** Âm thanh được gửi về máy tính qua giao thức giao tiếp và chuyển thành văn bản tiếng Việt; thiết bị chuyển sang trạng thái `Processing` (*Đang xử lý*).
3. **Nhận dạng Intent (AI/ML Module):** Văn bản được đưa qua classifier đang chọn. LR cho nhãn và xác suất dùng ngưỡng làm rõ; SVM dùng điểm quyết định để đối chứng phân loại. Joint v3 trên nhánh `hiep` dự đoán thêm hành động và slot.
4. **Quản lý trạng thái & Điều phối tác vụ (Task Manager & Dialogue):**
   - Nếu độ tin cậy thấp hơn ngưỡng hoặc thiếu tham số (ví dụ: chưa rõ thời lượng học), hệ thống chuyển sang trạng thái `Clarification` (*Chờ làm rõ*) và yêu cầu người dùng xác nhận.
   - Nếu đủ thông tin, bộ quản lý tác vụ thực thi hành động tương ứng hoặc chuyển sang module hội thoại mở.
5. **Phản hồi đa phương thức (TTS & Embedded UI):** Backend sinh câu trả lời bằng giọng nói (TTS), gửi tín hiệu trạng thái `Speaking` (*Đang trả lời*) và âm thanh về ESP32-S3 để phát ra loa đồng bộ với animation trên màn hình OLED/TFT, đồng thời ghi log độ trễ (*Latency*) của toàn bộ quá trình.

## 🛠️ Công Nghệ & Phần Cứng Sử Dụng

| Phân hệ | Công nghệ / Thiết bị | Vai trò trong dự án |
| :--- | :--- | :--- |
| **AI / Machine Learning** | Python, Scikit-learn, Pandas, NumPy | Tiền xử lý dữ liệu tiếng Việt, trích xuất đặc trưng `TF-IDF`, huấn luyện `Logistic Regression` / `SVM`, đánh giá `Precision`, `Recall`, `Macro-F1`, `Confusion Matrix` |
| **Backend & Voice** | Python, REST API / Serial / WebSocket, STT & TTS Engine | Điều phối tác vụ, quản lý trạng thái phiên học, hội thoại mở, chuyển đổi giọng nói ↔ văn bản và ghi log thời gian xử lý |
| **Vi điều khiển & Firmware** | C/C++ (Arduino / ESP-IDF), ESP32-S3 | Đọc sự kiện nút nhấn, thu/phát âm thanh, quản lý State Machine thiết bị và truyền nhận dữ liệu với máy tính |
| **Linh kiện ngoại vi & UI** | Màn hình OLED/TFT, Microphone, Loa & Mạch khuếch đại âm thanh, Nút nhấn | Hiển thị biểu cảm theo trạng thái và giao tiếp âm thanh trực tiếp với người dùng |

## 📂 Cấu trúc mã và các phiên bản

| Vị trí | Nội dung |
| --- | --- |
| `experiments/minimate_synthetic_v1/` | CSV nguồn, split, mã training/eval, model LR/SVM và bảng validation |
| `minimate-server/` | Submodule FastAPI/WebSocket, Qwen-ASR, BamiBERT và bộ nạp TF-IDF + LR |
| `minimate-esp/` | Submodule firmware ESP32-S3, OLED, micro, nút bấm và loa |
| `requirements.txt` | Môi trường mặc định cho thực nghiệm LR/SVM |
| Nhánh `hiep` | Bản Joint v3 độc lập, ASR Zipformer + NLU ONNX INT8 + TTS Piper |

Joint v3 nằm trên nhánh `hiep`, commit `b358f7217862c0069a58e0e55d225c84a3f445a1` tại thời điểm cập nhật hướng dẫn. Mỗi phiên bản có README và requirements riêng. Cài vào môi trường ảo riêng cho từng phiên bản.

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

### 3. Server Qwen-ASR và ESP32

Server yêu cầu Python 3.12 theo README của submodule. Tạo môi trường riêng trong `minimate-server`. Với NVIDIA GPU, cài PyTorch tương thích driver bằng hướng dẫn của server trước khi cài requirements.

Ví dụ Windows PowerShell từ gốc repo.

```powershell
cd minimate-server
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
New-Item -ItemType Directory -Force models/minimate_synthetic_v1 | Out-Null
Copy-Item ../experiments/minimate_synthetic_v1/artifacts/intent_pipeline.joblib models/minimate_synthetic_v1/
Copy-Item ../experiments/minimate_synthetic_v1/artifacts/inference_config.json models/minimate_synthetic_v1/
```

Sửa `.env` để chọn model khởi động. Muốn dùng LR, đặt `INTENT_DEFAULT_MODEL=tfidf_lr` và `INTENT_TFIDF_DIR=models/minimate_synthetic_v1`. BamiBERT là lựa chọn còn lại theo cấu hình server.

```powershell
.\.venv\Scripts\python.exe server.py
```

Xem [hướng dẫn server](minimate-server/README.md) để cấu hình GPU, tải model, kiểm tra `/ready`, mở dashboard và chọn model. Hai file LR được sao chép từ `experiments/` vào thư mục model cục bộ của server. Thư mục đó được quy định bởi `.gitignore` riêng của submodule.

Firmware, chân kết nối và thư viện Arduino nằm trong [hướng dẫn ESP32](minimate-esp/README.md). Mở `minimate-esp/minimate-esp32s3-client.ino`, tạo `config.h` từ `config.example.h` và đặt thông tin Wi-Fi/server theo hướng dẫn.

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

Các bản ghi tạm, âm thanh TTS, cache, môi trường ảo và thông tin kết nối cục bộ được bỏ qua. `.env.example`, `config.example.h`, dataset, báo cáo và model trong thư mục thực nghiệm được theo dõi. Git áp dụng `.gitignore` của từng submodule cho tệp trong repo con.

## 📊 Chỉ Số Đánh Giá Hệ Thống

- **Đánh giá mô hình phân loại Intent:**
  - Độ chính xác theo từng lớp và toàn cục: `Precision`, `Recall`, `Macro-F1`.
  - Ma trận nhầm lẫn (`Confusion Matrix`) giữa các nhóm intent.
  - Phân tích lỗi nhận dạng trên câu lệnh nhiễu từ STT và hiệu quả của ngưỡng yêu cầu làm rõ (*Clarification Threshold*).
- **Đánh giá hiệu năng & Trải nghiệm thiết bị:**
  - Độ trễ toàn trình (*End-to-End Latency*) từ thời điểm người dùng nhấn nút nói đến khi thiết bị phát âm thanh và đổi biểu cảm phản hồi.
  - Tốc độ làm tươi khung hình animation trên màn hình OLED/TFT và độ ổn định khi hoạt động liên tục.

## 👥 Thành Viên Nhóm 10 & Phân Công Trách Nhiệm

| STT | Họ và tên | Mã SV / GitHub | Vai trò chính | Sản phẩm bàn giao trọng tâm |
| :---: | :--- | :--- | :--- | :--- |
| 1 | **Phạm Thị Ngọc Anh** *(Trưởng nhóm)* | `24022943` | AI/ML, Dataset & Quản lý tích hợp phần mềm | Dataset tiếng Việt & hướng dẫn gán nhãn, Keyword Baseline, Model `TF-IDF + LR/SVM`, Báo cáo đánh giá ML, Cấu trúc Git |
| 2 | **Nguyễn Ngọc Hiệp** | `23021545` | Backend, Quản lý tác vụ, Hội thoại & STT/TTS | Chương trình xử lý chính, Intent API, Task Manager (6 tác vụ), Module hội thoại mở, tích hợp STT/TTS, Công cụ ghi log |
| 3 | **Nguyễn Quốc Đạt** | `24022961` | Phần cứng, Firmware ESP32-S3 & Giao tiếp | Sơ đồ mạch, Danh sách linh kiện (BOM), Firmware C/C++ (6 trạng thái & nút nhấn), Giao thức ESP32 ↔ PC, Prototype phần cứng |
| 4 | **Nguyễn Ngọc Khôi Nguyên** | `24020254` | Embedded UI, Biểu cảm hoạt họa & UX | Code giao diện OLED/TFT, Bộ biểu cảm theo trạng thái, State Machine biểu cảm, Tài liệu mapping trạng thái → biểu cảm |

## 📅 Kế hoạch ban đầu (Tuần 9 – Tuần 12)

| Giai đoạn | Thời gian | Trọng tâm thực hiện | Mốc kiểm soát (Milestone) |
| :--- | :--- | :--- | :--- |
| **Tuần 1** *(Tuần 9)* | `02/11 – 08/11/2026` | Khảo sát kiến trúc, chốt danh sách intent, thu thập & chia tập dataset tiếng Việt, xây dựng baseline từ khóa, thiết kế sơ đồ mạch ESP32-S3 & prototype biểu cảm | **M1:** Chốt kiến trúc hệ thống, hoàn thành Dataset v1, Baseline & kiểm tra xong linh kiện rời |
| **Tuần 2** *(Tuần 10)* | `09/11 – 15/11/2026` | Huấn luyện mô hình `TF-IDF + LR/SVM`, xây dựng Intent API & Task Manager 6 tác vụ, lập trình firmware nút nhấn/6 trạng thái & State Machine biểu cảm | **M2:** Model ML đạt chuẩn, Task Manager chạy đủ 6 tác vụ & giao thức 2 chiều ESP32 ↔ PC hoạt động |
| **Tuần 3** *(Tuần 11)* | `16/11 – 22/11/2026` | Tích hợp STT/TTS, lắp ráp hoàn chỉnh phần cứng vào vỏ thiết bị, ghép nối màn hình thật & đồng bộ toàn bộ pipeline liên module | **M3:** Hoàn thiện Prototype phần cứng & thông suốt luồng Giọng nói → AI/Backend → Thiết bị |
| **Tuần 4** *(Tuần 12)* | `23/11 – 29/11/2026` | Kiểm thử End-to-End, đo kiểm latency từ nút nhấn đến phản hồi, đánh giá UX, hoàn thiện báo cáo ML & diễn tập kịch bản Demo | **M4:** Hệ thống đạt chỉ số `Macro-F1` & độ trễ mục tiêu; hoàn tất tài liệu và sẵn sàng bảo vệ Demo |


## Thực nghiệm TF-IDF + Logistic Regression và SVM

Mã huấn luyện, CSV nguồn, các tập chia, hai model đã lưu và bảng validation nằm trong [experiments/minimate_synthetic_v1](experiments/minimate_synthetic_v1/README.md). Bộ này dùng 1.796 câu tổng hợp, ngưỡng LR 0,40 được chọn trên validation. Trạng thái rà soát nguồn và các thay đổi nhãn được ghi trong gói. Xem README của thực nghiệm để cài đặt, chạy lại và lấy hai file model/config cho server.
