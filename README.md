# MINIMATE Joint v3 — Bản Độc Lập Tinh Giản (100% ONNX Runtime · Offline CPU)

Phiên bản đóng gói gọn nhẹ (~211 MB cả 3 model), chạy **100% offline trên CPU** bằng **ONNX Runtime** — **không cần cài PyTorch hay Transformers**:

| Thành phần | Model / Engine | Kích thước | Độ trễ CPU (i5) |
|---|---|---:|---:|
| **ASR** (Giọng nói → Văn bản) | `Zipformer-30M-RNNT-6000h INT8 + BPE Hotwords` (`sherpa-onnx`) | ~34 MB | ~45–150 ms |
| **NLU** (Hiểu ý định + Hành động + Slot) | `hf_joint_v3` **ONNX INT8** — 3-Head (7 Intent + 16 Sub-Action + 15 Slot BIO) | **99,5 MB** | **~14,7 ms** |
| **TTS** (Văn bản → Giọng nói) | `Piper vi_VN-vais1000-medium ONNX` (`piper-tts`) | ~63 MB | ~150–300 ms (cache `< 2 ms`) |


---

## Cấu trúc thư mục

```text
minimate_joint_v3/
├── docs/
│   └── MINIMATE_Slide_Technical_Summary.md   # Tài liệu kỹ thuật & điểm số cho slide báo cáo
├── models/
│   ├── hf_joint_v3/                          # joint_model_int8.onnx (99,5 MB) + tokenizer.json
│   ├── sherpa-onnx-zipformer-vi-30M-int8-2026-02-09/
│   └── vits-piper-vi_VN-vais1000-medium/
├── src/minimate/
│   ├── asr.py                                # ZipformerASR + hotwords + chuẩn hóa "minimate"
│   ├── nlu_joint.py                          # HFJointIntentSlotClassifier (ONNX INT8 + Rust tokenizers)
│   ├── slot_normalizer.py                    # Chuẩn hóa slot ngày/giờ/lặp + 2 lớp an toàn
│   ├── task_manager.py                       # Bộ điều phối phiên học, lịch nhắc, FAQ, OOS
│   ├── tts.py                                # PiperTTS + NullTTS + chuẩn hóa ngày/giờ đọc
│   ├── pipeline.py                           # Pipeline 1 lượt: Audio → ASR → NLU → TM → TTS
│   ├── monitor_server.py                     # FastAPI + WebSocket server nội bộ (127.0.0.1)
│   └── web/                                  # Giao diện theo dõi Live Inspector + Logs
├── tests/
│   └── test_standalone_v3.py                 # Bộ kiểm thử tự chứa + smoke test offline
├── requirements.txt                          # Thuần ONNX (không cần PyTorch)
└── run_minimate.ps1
```

---

## Cách chạy nhanh (Windows PowerShell)

### 1. Chạy trực tiếp trên máy hiện tại (tự nhận diện `.venv` cục bộ hoặc `..\minimate\.venv_voice`)

```powershell
cd d:\student\TTNT\minimate_joint_v3
.\run_minimate.ps1
```

Tùy chọn:
- Tắt loa TTS: `.\run_minimate.ps1 -Tts null`
- Đổi cổng: `.\run_minimate.ps1 -Port 8766`
- Không tự mở trình duyệt: `.\run_minimate.ps1 -NoBrowser`

### 2. Cài mới trên máy khác (cực nhẹ — không cần PyTorch)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
.\run_minimate.ps1
```

### 3. Chạy kiểm thử tự chứa

```powershell
cd d:\student\TTNT\minimate_joint_v3
$env:PYTHONPATH = "d:\student\TTNT\minimate_joint_v3\src"
python -m unittest discover -s tests -v
```

---
## 4. 
ấn đúp file .bat


