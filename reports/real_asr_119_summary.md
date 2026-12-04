# Thống kê kiểm thử 119 câu ASR thực tế — MINIMATE Joint v3 (ONNX INT8)

- **Pipeline**: `Zipformer-30M INT8 (ASR) → hf_joint_v3 3-Head ONNX INT8 (99,5 MB) → TaskManager`
- **Thời gian chạy 119 câu**: `1.87s` | **Độ trễ NLU**: TB `10.4 ms` · P95 `21.1 ms`

## Tổng hợp theo 7 Intent

| Intent kiểm thử | Tổng câu | ASR Khớp | ASR % | pred_intent Khớp | pred_intent % | Intent HL Khớp | Intent HL % | Action Khớp | Action % | E2E (ASR+HL+Act) | E2E % | NLU TB (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `greeting` | 8 | 7 | 87.5% | 8 | 100.0% | 8 | 100.0% | 8 | 100.0% | 7 | 87.5% | 5.1 |
| `focus_session_control` | 27 | 25 | 92.6% | 26 | 96.3% | 26 | 96.3% | 25 | 92.6% | 25 | 92.6% | 6.8 |
| `check_focus_session` | 11 | 10 | 90.9% | 11 | 100.0% | 11 | 100.0% | 11 | 100.0% | 10 | 90.9% | 7.4 |
| `schedule_reminder` | 36 | 33 | 91.7% | 36 | 100.0% | 36 | 100.0% | 36 | 100.0% | 33 | 91.7% | 8.4 |
| `repeat_response` | 5 | 3 | 60.0% | 4 | 80.0% | 3 | 60.0% | 3 | 60.0% | 3 | 60.0% | 18.1 |
| `open_question` | 12 | 11 | 91.7% | 12 | 100.0% | 12 | 100.0% | 12 | 100.0% | 11 | 91.7% | 25.1 |
| `out_of_scope` | 20 | 16 | 80.0% | 18 | 90.0% | 20 | 100.0% | 20 | 100.0% | 16 | 80.0% | 11.9 |
| **TỔNG CỘNG** | **119** | **105** | **88.2%** | **115** | **96.6%** | **116** | **97.5%** | **115** | **96.6%** | **105** | **88.2%** | **10.4** |

- Excel 3 sheet (có công thức động): `MINIMATE_Joint_v3_ONNX_INT8_ASR_119.xlsx`
- Bảng chi tiết 119 câu CSV: `real_asr_119_results.csv`
