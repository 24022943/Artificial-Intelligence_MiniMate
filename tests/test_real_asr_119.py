"""Regression test suite & 3-sheet Excel/CSV/Markdown reporter on 119 REAL human-voice Vietnamese ASR cases.

Evaluates the standalone pure-ONNX INT8 package (`hf_joint_v3` ONNX INT8 + `slot_normalizer` + `TaskManager`)
against the exact 119 user-recorded real ASR transcripts (excluding the 7 English-word cases while keeping
`MINIMATE`).

Usage:
    # As unittest (part of `python -m unittest discover -s tests -v`):
    $env:PYTHONPATH = "src"
    python -m unittest tests.test_real_asr_119 -v

    # Generate 3-sheet Excel (.xlsx), CSV, and Markdown report in reports/:
    $env:PYTHONPATH = "src"
    python tests/test_real_asr_119.py --report
"""
from __future__ import annotations

import csv
from datetime import datetime, timedelta, timezone
from pathlib import Path
import re
import statistics
import sys
import time
import unicodedata
import unittest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from minimate.nlu_joint import HFJointIntentSlotClassifier
from minimate.storage import SQLiteStore
from minimate.task_manager import SessionState, StudySession, TaskManager

DATA_CSV = Path(__file__).resolve().parent / "data" / "user_real_asr_126_raw.csv"
ENGLISH_WORD_RE = re.compile(r"\b(?:pomodoro|camera|file|youtube|video|deadline)\b", re.IGNORECASE)
INTENTS = (
    "greeting",
    "focus_session_control",
    "check_focus_session",
    "schedule_reminder",
    "repeat_response",
    "open_question",
    "out_of_scope",
)
DIGITS_VI = ["không", "một", "hai", "ba", "bốn", "năm", "sáu", "bảy", "tám", "chín"]


def int_to_vi_words(n: int) -> str:
    if n < 10:
        return DIGITS_VI[n]
    if n < 20:
        ones = n % 10
        if ones == 0:
            return "mười"
        if ones == 5:
            return "mười lăm"
        return f"mười {DIGITS_VI[ones]}"
    tens, ones = divmod(n, 10)
    if ones == 0:
        return f"{DIGITS_VI[tens]} mươi"
    if ones == 1:
        return f"{DIGITS_VI[tens]} mươi mốt"
    if ones == 5:
        return f"{DIGITS_VI[tens]} mươi lăm"
    return f"{DIGITS_VI[tens]} mươi {DIGITS_VI[ones]}"


def digits_to_vi_text(text: str) -> str:
    return re.sub(r"\b\d+\b", lambda m: int_to_vi_words(int(m.group(0))), text)


def norm_compare(text: str) -> str:
    s = unicodedata.normalize("NFC", text).strip().lower()
    s = re.sub(r"[.,!?;:\"'()\-]+", " ", s)
    s = s.replace("huỷ", "hủy")
    return " ".join(s.split())


def setup_precondition(tm: TaskManager, store: SQLiteStore, pre: str, now: datetime, tz: timezone) -> None:
    if "ACTIVE" in pre:
        tm.session = StudySession(SessionState.ACTIVE, 25, now - timedelta(minutes=10))
    elif "PAUSED" in pre:
        tm.session = StudySession(SessionState.PAUSED, 25, now - timedelta(minutes=15), remaining_seconds=900)
    elif "COMPLETED" in pre:
        tm.session = StudySession(SessionState.COMPLETED, 25, now - timedelta(hours=1))
    if "phản hồi" in pre and "chưa có" not in pre:
        tm.last_response = "Chào bạn, mình là MINIMATE. Mình có thể hỗ trợ gì cho bạn?"
    tomorrow_9 = datetime(2026, 12, 3, 9, 0, tzinfo=tz)
    tomorrow_14 = datetime(2026, 12, 3, 14, 0, tzinfo=tz)
    if "ĐÚNG 1 nhắc 'đi học' ngày mai" in pre or "DB đã có nhắc 'đi học'" in pre:
        store.add_reminder("đi học", tomorrow_9, now)
    elif ">= 2 nhắc 'đi học' ngày mai" in pre:
        store.add_reminder("đi học", tomorrow_9, now)
        store.add_reminder("đi học", tomorrow_14, now)
    elif "Vừa tạo 1 lời nhắc trước đó" in pre:
        store.add_reminder("nộp bài", tomorrow_9, now)
    elif "lịch lặp 'học bài' mỗi ngày" in pre:
        store.add_reminder(
            "học bài",
            tomorrow_9,
            now,
            repeat_rule={"frequency": "daily", "weekdays": [], "hour": 9, "minute": 0},
        )
    elif "DB đã có" in pre:
        store.add_reminder("đi học", tomorrow_9, now)


def evaluate_real_asr_119(classifier: HFJointIntentSlotClassifier | None = None) -> dict:
    if classifier is None:
        classifier = HFJointIntentSlotClassifier(ROOT / "models" / "hf_joint_v3", num_threads=4)

    with DATA_CSV.open("r", encoding="utf-8-sig", newline="") as f:
        all_rows = list(csv.DictReader(f))
    rows = [r for r in all_rows if not ENGLISH_WORD_RE.search(r["Câu kiểm thử (input)"])]

    tz = timezone(timedelta(hours=7))
    eval_now = datetime(2026, 12, 2, 10, 0, 0, tzinfo=tz)

    # Warm up ONNX Runtime once before measuring latency
    classifier.classify("xin chào")

    results: list[dict] = []
    clf_latencies: list[float] = []
    started = time.perf_counter()

    for row in rows:
        tc_id = row["id"].strip()
        ig = row["Intent kiểm thử"].strip()
        cg = row["Trường hợp kiểm thử"].strip()
        pre = row["Điều kiện trước"].strip()
        input_words = digits_to_vi_text(row["Câu kiểm thử (input)"].strip())
        asr_display = row["ASR thực tế"].strip()
        asr_for_pipeline = asr_display.lower()
        exp_intent = row["Intent kỳ vọng"].strip()
        exp_action = row["Action kỳ vọng"].strip()

        asr_match = norm_compare(input_words) == norm_compare(asr_display)

        store = SQLiteStore(":memory:")
        tm = TaskManager(classifier=classifier, store=store)
        setup_precondition(tm, store, pre, eval_now, tz)
        resp = tm.handle(asr_for_pipeline, now=eval_now, log_technical=False)
        store.close()

        clf_ms = float((resp.latency_ms or {}).get("classifier", 0.0))
        clf_latencies.append(clf_ms)

        pred_intent = resp.predicted_intent or resp.intent
        eff_intent = resp.intent
        slots_str = " | ".join(f"{s['label']}={s['text']}" for s in (resp.slots or ()))
        results.append({
            "id": tc_id,
            "intent_group": ig,
            "case_group": cg,
            "precondition": pre,
            "input_text": input_words,
            "asr_text": asr_display,
            "asr_match": asr_match,
            "exp_intent": exp_intent,
            "pred_intent": pred_intent,
            "sub_action": resp.sub_action or "",
            "slots_text": slots_str,
            "confidence": round(float(resp.confidence), 4),
            "pred_match": pred_intent == exp_intent,
            "eff_intent": eff_intent,
            "routing_reason": resp.routing_reason,
            "eff_match": eff_intent == exp_intent,
            "exp_action": exp_action,
            "act_action": resp.action,
            "act_route": resp.route,
            "act_match": resp.action == exp_action,
            "clf_ms": round(clf_ms, 2),
            "response_text": resp.text,
        })

    elapsed = time.perf_counter() - started
    n = len(results)
    lat_sorted = sorted(clf_latencies)
    return {
        "n": n,
        "elapsed_s": elapsed,
        "asr_ok": sum(r["asr_match"] for r in results),
        "pred_ok": sum(r["pred_match"] for r in results),
        "eff_ok": sum(r["eff_match"] for r in results),
        "act_ok": sum(r["act_match"] for r in results),
        "e2e_ok": sum(r["asr_match"] and r["eff_match"] and r["act_match"] for r in results),
        "all4_ok": sum(r["asr_match"] and r["pred_match"] and r["eff_match"] and r["act_match"] for r in results),
        "mean_clf_ms": statistics.mean(clf_latencies),
        "p95_clf_ms": lat_sorted[int(0.95 * (n - 1))],
        "results": results,
    }


def build_excel_report(summary: dict, out_xlsx: Path) -> Path | None:
    try:
        from openpyxl import Workbook
        from openpyxl.formatting.rule import CellIsRule
        from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
        from openpyxl.utils import get_column_letter
    except ImportError:
        return None

    results = summary["results"]
    navy, slate, zebra, border_color = "1B365D", "2E5266", "F8FAFC", "CBD5E1"
    green_bg, green_fg = "DCFCE7", "166534"
    red_bg, red_fg = "FEE2E2", "991B1B"
    light_blue = "E8F1F8"

    thin = Side(style="thin", color=border_color)
    border = Border(left=thin, right=thin, top=thin, bottom=thin)
    font_title = Font(name="Calibri", size=14, bold=True, color="FFFFFF")
    font_sub = Font(name="Calibri", size=10.5, italic=True, color="E2E8F0")
    font_header = Font(name="Calibri", size=10, bold=True, color="FFFFFF")
    font_body = Font(name="Calibri", size=10, color="1E293B")
    font_bold = Font(name="Calibri", size=10, bold=True, color="1E293B")
    font_mono = Font(name="Consolas", size=9.5, color="0F172A")
    fill_navy = PatternFill("solid", fgColor=navy)
    fill_slate = PatternFill("solid", fgColor=slate)
    fill_zebra = PatternFill("solid", fgColor=zebra)
    fill_white = PatternFill("solid", fgColor="FFFFFF")
    fill_light = PatternFill("solid", fgColor=light_blue)
    fill_green = PatternFill("solid", fgColor=green_bg)
    fill_red = PatternFill("solid", fgColor=red_bg)

    wb = Workbook()

    # --- Sheet 1: Ket_Qua_ASR_119 ---
    ws = wb.active
    s1 = "Ket_Qua_ASR_119"
    ws.title = s1
    ws.views.sheetView[0].showGridLines = True

    headers = [
        "id", "Intent kiểm thử", "Trường hợp kiểm thử", "Điều kiện trước",
        "Câu kiểm thử (input)", "ASR thực tế", "ASR (Khớp / Không khớp)",
        "Intent kỳ vọng", "predicted_intent", "sub_action (Head 2)", "Slots (Head 3)",
        "Confidence", "predicted_intent (Khớp / Không khớp)",
        "Intent hiệu lực", "Lý do điều hướng", "Intent hiệu lực (Khớp / Không khớp)",
        "Action kỳ vọng", "Action thực tế", "Route thực tế", "Action (Khớp / Không khớp)",
        "NLU (ms)", "Phản hồi MINIMATE",
    ]
    ncols = len(headers)

    ws.merge_cells(start_row=1, start_column=1, end_row=1, end_column=ncols)
    ws["A1"] = f"KẾT QUẢ KIỂM THỬ ĐƠN LƯỢT QUA ASR THỰC TẾ ({len(results)} CA THUẦN VIỆT — ZipformerASR → hf_joint_v3 ONNX INT8 → TaskManager)"
    ws["A1"].font = font_title
    ws["A1"].fill = fill_navy
    ws["A1"].alignment = Alignment(horizontal="left", vertical="center", indent=1)
    ws.row_dimensions[1].height = 30

    ws.merge_cells(start_row=2, start_column=1, end_row=2, end_column=ncols)
    ws["A2"] = (
        f"Bản độc lập minimate_joint_v3 (100% ONNX INT8, không PyTorch) · "
        f"NLU TB: {summary['mean_clf_ms']:.1f} ms | P95: {summary['p95_clf_ms']:.1f} ms | Tổng {summary['elapsed_s']:.2f}s."
    )
    ws["A2"].font = font_sub
    ws["A2"].fill = fill_slate
    ws["A2"].alignment = Alignment(horizontal="left", vertical="center", indent=1)
    ws.row_dimensions[2].height = 22
    ws.row_dimensions[3].height = 8

    for c_idx, h in enumerate(headers, 1):
        cell = ws.cell(row=4, column=c_idx, value=h)
        cell.font = font_header
        cell.fill = fill_navy
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        cell.border = border
    ws.row_dimensions[4].height = 30

    start_row = 5
    for idx, r in enumerate(results):
        row_num = start_row + idx
        vals = [
            r["id"], r["intent_group"], r["case_group"], r["precondition"],
            r["input_text"], r["asr_text"], "Khớp" if r["asr_match"] else "Không khớp",
            r["exp_intent"], r["pred_intent"], r["sub_action"], r["slots_text"],
            r["confidence"], "Khớp" if r["pred_match"] else "Không khớp",
            r["eff_intent"], r["routing_reason"], "Khớp" if r["eff_match"] else "Không khớp",
            r["exp_action"], r["act_action"], r["act_route"], "Khớp" if r["act_match"] else "Không khớp",
            r["clf_ms"], r["response_text"],
        ]
        fill = fill_zebra if idx % 2 == 1 else fill_white
        for c_idx, v in enumerate(vals, 1):
            cell = ws.cell(row=row_num, column=c_idx, value=v)
            cell.border = border
            cell.fill = fill
            if c_idx in (1, 7, 12, 13, 16, 20, 21):
                cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
            else:
                cell.alignment = Alignment(horizontal="left", vertical="center", wrap_text=True)
            if c_idx in (1, 2, 8, 9, 10, 11, 14, 15, 17, 18, 19):
                cell.font = font_mono
            else:
                cell.font = font_body
            if c_idx == 12:
                cell.number_format = "0.0000"
            elif c_idx == 21:
                cell.number_format = "0.0"
        ws.row_dimensions[row_num].height = 28

    end_row = start_row + len(results) - 1
    ws.freeze_panes = "A5"
    ws.auto_filter.ref = f"A4:{get_column_letter(ncols)}{end_row}"

    for col_letter in ("G", "M", "P", "T"):
        rng = f"{col_letter}{start_row}:{col_letter}{end_row}"
        ws.conditional_formatting.add(rng, CellIsRule(operator="equal", formula=['"Khớp"'], fill=fill_green, font=Font(bold=True, color=green_fg)))
        ws.conditional_formatting.add(rng, CellIsRule(operator="equal", formula=['"Không khớp"'], fill=fill_red, font=Font(bold=True, color=red_fg)))

    widths = [9, 22, 34, 24, 36, 36, 15, 22, 22, 20, 30, 11, 15, 22, 18, 15, 24, 24, 22, 15, 11, 48]
    for i, w in enumerate(widths, 1):
        ws.column_dimensions[get_column_letter(i)].width = w

    # --- Sheet 2: Tong_Hop_Truong_Hop ---
    ws2 = wb.create_sheet("Tong_Hop_Truong_Hop")
    ws2.views.sheetView[0].showGridLines = True
    s2_headers = [
        "Intent kiểm thử", "Trường hợp kiểm thử", "Số câu",
        "ASR %", "pred_intent %", "Intent HL %", "Action %",
        "E2E % (ASR+HL+Act)", "NLU TB (ms)",
    ]
    ws2.merge_cells("A1:I1")
    ws2["A1"] = "TỔNG HỢP THEO TRƯỜNG HỢP — MINIMATE JOINT V3 (ONNX INT8)"
    ws2["A1"].font = font_title
    ws2["A1"].fill = fill_navy
    ws2["A1"].alignment = Alignment(horizontal="left", vertical="center", indent=1)
    ws2.row_dimensions[1].height = 28

    ws2.merge_cells("A2:I2")
    ws2["A2"] = "Tự động tính tỷ lệ Khớp ASR, predicted_intent (hf_joint_v3 ONNX INT8), Intent hiệu lực, Action, E2E và độ trễ NLU."
    ws2["A2"].font = font_sub
    ws2["A2"].fill = fill_slate
    ws2["A2"].alignment = Alignment(horizontal="left", vertical="center", indent=1)
    ws2.row_dimensions[2].height = 22
    ws2.row_dimensions[3].height = 8

    for c_idx, h in enumerate(s2_headers, 1):
        cell = ws2.cell(row=4, column=c_idx, value=h)
        cell.font = font_header
        cell.fill = fill_navy
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        cell.border = border
    ws2.row_dimensions[4].height = 28

    seen_groups: list[tuple[str, str]] = []
    for r in results:
        key = (r["intent_group"], r["case_group"])
        if key not in seen_groups:
            seen_groups.append(key)

    for idx, (ig, cg) in enumerate(seen_groups):
        rnum = 5 + idx
        fill = fill_zebra if idx % 2 == 1 else fill_white
        ws2.cell(rnum, 1, ig).font = font_mono
        ws2.cell(rnum, 2, cg).font = font_body
        ws2.cell(rnum, 3, f'=COUNTIFS({s1}!$B$5:$B${end_row},A{rnum},{s1}!$C$5:$C${end_row},B{rnum})').font = font_bold
        ws2.cell(rnum, 4, f'=IF(C{rnum}=0,0,COUNTIFS({s1}!$B$5:$B${end_row},A{rnum},{s1}!$C$5:$C${end_row},B{rnum},{s1}!$G$5:$G${end_row},"Khớp")/C{rnum})')
        ws2.cell(rnum, 5, f'=IF(C{rnum}=0,0,COUNTIFS({s1}!$B$5:$B${end_row},A{rnum},{s1}!$C$5:$C${end_row},B{rnum},{s1}!$M$5:$M${end_row},"Khớp")/C{rnum})')
        ws2.cell(rnum, 6, f'=IF(C{rnum}=0,0,COUNTIFS({s1}!$B$5:$B${end_row},A{rnum},{s1}!$C$5:$C${end_row},B{rnum},{s1}!$P$5:$P${end_row},"Khớp")/C{rnum})')
        ws2.cell(rnum, 7, f'=IF(C{rnum}=0,0,COUNTIFS({s1}!$B$5:$B${end_row},A{rnum},{s1}!$C$5:$C${end_row},B{rnum},{s1}!$T$5:$T${end_row},"Khớp")/C{rnum})')
        ws2.cell(rnum, 8, f'=IF(C{rnum}=0,0,COUNTIFS({s1}!$B$5:$B${end_row},A{rnum},{s1}!$C$5:$C${end_row},B{rnum},{s1}!$G$5:$G${end_row},"Khớp",{s1}!$P$5:$P${end_row},"Khớp",{s1}!$T$5:$T${end_row},"Khớp")/C{rnum})')
        ws2.cell(rnum, 9, f'=IF(C{rnum}=0,0,AVERAGEIFS({s1}!$U$5:$U${end_row},{s1}!$B$5:$B${end_row},A{rnum},{s1}!$C$5:$C${end_row},B{rnum}))')
        for c_idx in range(1, 10):
            cell = ws2.cell(rnum, c_idx)
            cell.fill = fill
            cell.border = border
            if c_idx >= 3:
                cell.alignment = Alignment(horizontal="center", vertical="center")
                if c_idx >= 4:
                    cell.font = font_body
                    cell.number_format = "0.0" if c_idx == 9 else "0.0%"
            else:
                cell.alignment = Alignment(horizontal="left", vertical="center", wrap_text=True)
        ws2.row_dimensions[rnum].height = 24

    for i, w in enumerate([22, 46, 10, 11, 15, 14, 12, 18, 13], 1):
        ws2.column_dimensions[get_column_letter(i)].width = w
    ws2.freeze_panes = "A5"

    # --- Sheet 3: Tong_Hop_Intent ---
    ws3 = wb.create_sheet("Tong_Hop_Intent")
    ws3.views.sheetView[0].showGridLines = True
    s3_headers = [
        "Intent kiểm thử", "Tổng câu",
        "ASR Khớp", "ASR %",
        "pred_intent Khớp", "pred_intent %",
        "Intent HL Khớp", "Intent HL %",
        "Action Khớp", "Action %",
        "E2E (ASR+HL+Act)", "E2E %",
        "NLU TB (ms)",
    ]
    ws3.merge_cells("A1:M1")
    ws3["A1"] = "TỔNG HỢP KẾT QUẢ THEO 7 INTENT — MINIMATE JOINT V3 (ONNX INT8)"
    ws3["A1"].font = font_title
    ws3["A1"].fill = fill_navy
    ws3["A1"].alignment = Alignment(horizontal="left", vertical="center", indent=1)
    ws3.row_dimensions[1].height = 28

    ws3.merge_cells("A2:M2")
    ws3["A2"] = "So sánh đầy đủ ASR (Zipformer), predicted_intent gốc (hf_joint_v3 ONNX INT8), Intent hiệu lực (sau TaskManager), Action, E2E và độ trễ NLU."
    ws3["A2"].font = font_sub
    ws3["A2"].fill = fill_slate
    ws3["A2"].alignment = Alignment(horizontal="left", vertical="center", indent=1)
    ws3.row_dimensions[2].height = 22
    ws3.row_dimensions[3].height = 8

    for c_idx, h in enumerate(s3_headers, 1):
        cell = ws3.cell(row=4, column=c_idx, value=h)
        cell.font = font_header
        cell.fill = fill_navy
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        cell.border = border
    ws3.row_dimensions[4].height = 28

    for idx, ig in enumerate(INTENTS):
        rnum = 5 + idx
        fill = fill_zebra if idx % 2 == 1 else fill_white
        ws3.cell(rnum, 1, ig).font = font_mono
        ws3.cell(rnum, 2, f'=COUNTIF({s1}!$B$5:$B${end_row},A{rnum})')
        ws3.cell(rnum, 3, f'=COUNTIFS({s1}!$B$5:$B${end_row},A{rnum},{s1}!$G$5:$G${end_row},"Khớp")')
        ws3.cell(rnum, 4, f'=IF(B{rnum}=0,0,C{rnum}/B{rnum})')
        ws3.cell(rnum, 5, f'=COUNTIFS({s1}!$B$5:$B${end_row},A{rnum},{s1}!$M$5:$M${end_row},"Khớp")')
        ws3.cell(rnum, 6, f'=IF(B{rnum}=0,0,E{rnum}/B{rnum})')
        ws3.cell(rnum, 7, f'=COUNTIFS({s1}!$B$5:$B${end_row},A{rnum},{s1}!$P$5:$P${end_row},"Khớp")')
        ws3.cell(rnum, 8, f'=IF(B{rnum}=0,0,G{rnum}/B{rnum})')
        ws3.cell(rnum, 9, f'=COUNTIFS({s1}!$B$5:$B${end_row},A{rnum},{s1}!$T$5:$T${end_row},"Khớp")')
        ws3.cell(rnum, 10, f'=IF(B{rnum}=0,0,I{rnum}/B{rnum})')
        ws3.cell(rnum, 11, f'=COUNTIFS({s1}!$B$5:$B${end_row},A{rnum},{s1}!$G$5:$G${end_row},"Khớp",{s1}!$P$5:$P${end_row},"Khớp",{s1}!$T$5:$T${end_row},"Khớp")')
        ws3.cell(rnum, 12, f'=IF(B{rnum}=0,0,K{rnum}/B{rnum})')
        ws3.cell(rnum, 13, f'=IF(B{rnum}=0,0,AVERAGEIF({s1}!$B$5:$B${end_row},A{rnum},{s1}!$U$5:$U${end_row}))')
        for c_idx in range(1, 14):
            cell = ws3.cell(rnum, c_idx)
            cell.fill = fill
            cell.border = border
            if c_idx == 1:
                cell.alignment = Alignment(horizontal="left", vertical="center")
            else:
                cell.alignment = Alignment(horizontal="center", vertical="center")
                cell.font = font_body
                if c_idx in (4, 6, 8, 10, 12):
                    cell.number_format = "0.0%"
                elif c_idx == 13:
                    cell.number_format = "0.0"
        ws3.row_dimensions[rnum].height = 24

    tot_r = 5 + len(INTENTS)
    ws3.cell(tot_r, 1, "TỔNG CỘNG").font = font_bold
    for col_idx in (2, 3, 5, 7, 9, 11):
        col_l = get_column_letter(col_idx)
        ws3.cell(tot_r, col_idx, f"=SUM({col_l}5:{col_l}{tot_r - 1})").font = font_bold
    for num_col, pct_col in ((3, 4), (5, 6), (7, 8), (9, 10), (11, 12)):
        nl = get_column_letter(num_col)
        c = ws3.cell(tot_r, pct_col, f"=IF(B{tot_r}=0,0,{nl}{tot_r}/B{tot_r})")
        c.font = font_bold
        c.number_format = "0.0%"
    c_lat = ws3.cell(tot_r, 13, f"=AVERAGE({s1}!$U$5:$U${end_row})")
    c_lat.font = font_bold
    c_lat.number_format = "0.0"
    for c_idx in range(1, 14):
        cell = ws3.cell(tot_r, c_idx)
        cell.fill = fill_light
        cell.border = border
        cell.alignment = Alignment(horizontal="left" if c_idx == 1 else "center", vertical="center")
    ws3.row_dimensions[tot_r].height = 26

    for i, w in enumerate([24, 11, 11, 10, 16, 13, 15, 12, 13, 11, 16, 10, 13], 1):
        ws3.column_dimensions[get_column_letter(i)].width = w
    ws3.freeze_panes = "A5"

    out_xlsx.parent.mkdir(parents=True, exist_ok=True)
    wb.save(out_xlsx)
    return out_xlsx


def print_report(summary: dict) -> None:
    n = summary["n"]
    print(f"\n=== STANDALONE MINIMATE JOINT V3 (ONNX INT8) — 119 REAL HUMAN ASR ({summary['elapsed_s']:.2f}s) ===")
    print(f"  ASR Khớp                 : {summary['asr_ok']:3d}/{n} ({summary['asr_ok']/n*100:.1f}%)")
    print(f"  predicted_intent Khớp    : {summary['pred_ok']:3d}/{n} ({summary['pred_ok']/n*100:.1f}%)")
    print(f"  Intent hiệu lực Khớp     : {summary['eff_ok']:3d}/{n} ({summary['eff_ok']/n*100:.1f}%)")
    print(f"  Action Khớp              : {summary['act_ok']:3d}/{n} ({summary['act_ok']/n*100:.1f}%)")
    print(f"  E2E (ASR+HL+Act)         : {summary['e2e_ok']:3d}/{n} ({summary['e2e_ok']/n*100:.1f}%) [clean ASR: {summary['e2e_ok']}/{summary['asr_ok']}]")
    print(f"  ALL 4 (ASR+Pred+HL+Act)  : {summary['all4_ok']:3d}/{n} ({summary['all4_ok']/n*100:.1f}%)")
    print(f"  NLU Latency (ONNX INT8)  : mean={summary['mean_clf_ms']:.1f} ms | P95={summary['p95_clf_ms']:.1f} ms")


def save_report(summary: dict, out_dir: Path | None = None) -> tuple[Path | None, Path, Path]:
    target_dir = out_dir or (ROOT / "reports")
    target_dir.mkdir(parents=True, exist_ok=True)
    xlsx_path = build_excel_report(summary, target_dir / "MINIMATE_Joint_v3_ONNX_INT8_ASR_119.xlsx")
    csv_path = target_dir / "real_asr_119_results.csv"
    md_path = target_dir / "real_asr_119_summary.md"

    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "id", "Intent kiểm thử", "Trường hợp kiểm thử", "Điều kiện trước",
            "Câu kiểm thử (input)", "ASR thực tế", "ASR (Khớp / Không khớp)",
            "Intent kỳ vọng", "predicted_intent", "sub_action (Head 2)", "Slots (Head 3)",
            "Confidence", "predicted_intent (Khớp / Không khớp)",
            "Intent hiệu lực", "Lý do điều hướng", "Intent hiệu lực (Khớp / Không khớp)",
            "Action kỳ vọng", "Action thực tế", "Route thực tế", "Action (Khớp / Không khớp)",
            "NLU (ms)", "Phản hồi MINIMATE",
        ])
        for r in summary["results"]:
            w.writerow([
                r["id"], r["intent_group"], r["case_group"], r["precondition"],
                r["input_text"], r["asr_text"], "Khớp" if r["asr_match"] else "Không khớp",
                r["exp_intent"], r["pred_intent"], r["sub_action"], r["slots_text"],
                r["confidence"], "Khớp" if r["pred_match"] else "Không khớp",
                r["eff_intent"], r["routing_reason"], "Khớp" if r["eff_match"] else "Không khớp",
                r["exp_action"], r["act_action"], r["act_route"], "Khớp" if r["act_match"] else "Không khớp",
                r["clf_ms"], r["response_text"],
            ])

    n = summary["n"]
    lines = [
        "# Thống kê kiểm thử 119 câu ASR thực tế — MINIMATE Joint v3 (ONNX INT8)",
        "",
        f"- **Pipeline**: `Zipformer-30M INT8 (ASR) → hf_joint_v3 3-Head ONNX INT8 (99,5 MB) → TaskManager`",
        f"- **Thời gian chạy 119 câu**: `{summary['elapsed_s']:.2f}s` | **Độ trễ NLU**: TB `{summary['mean_clf_ms']:.1f} ms` · P95 `{summary['p95_clf_ms']:.1f} ms`",
        "",
        "## Tổng hợp theo 7 Intent",
        "",
        "| Intent kiểm thử | Tổng câu | ASR Khớp | ASR % | pred_intent Khớp | pred_intent % | Intent HL Khớp | Intent HL % | Action Khớp | Action % | E2E (ASR+HL+Act) | E2E % | NLU TB (ms) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for ig in INTENTS:
        sub = [r for r in summary["results"] if r["intent_group"] == ig]
        c = len(sub)
        asr_k = sum(r["asr_match"] for r in sub)
        pred_k = sum(r["pred_match"] for r in sub)
        eff_k = sum(r["eff_match"] for r in sub)
        act_k = sum(r["act_match"] for r in sub)
        e2e_k = sum(r["asr_match"] and r["eff_match"] and r["act_match"] for r in sub)
        lat_m = statistics.mean(r["clf_ms"] for r in sub)
        lines.append(
            f"| `{ig}` | {c} | {asr_k} | {asr_k/c*100:.1f}% | {pred_k} | {pred_k/c*100:.1f}% | "
            f"{eff_k} | {eff_k/c*100:.1f}% | {act_k} | {act_k/c*100:.1f}% | "
            f"{e2e_k} | {e2e_k/c*100:.1f}% | {lat_m:.1f} |"
        )
    lines.append(
        f"| **TỔNG CỘNG** | **{n}** | **{summary['asr_ok']}** | **{summary['asr_ok']/n*100:.1f}%** | "
        f"**{summary['pred_ok']}** | **{summary['pred_ok']/n*100:.1f}%** | "
        f"**{summary['eff_ok']}** | **{summary['eff_ok']/n*100:.1f}%** | "
        f"**{summary['act_ok']}** | **{summary['act_ok']/n*100:.1f}%** | "
        f"**{summary['e2e_ok']}** | **{summary['e2e_ok']/n*100:.1f}%** | **{summary['mean_clf_ms']:.1f}** |"
    )
    lines.append("")
    if xlsx_path:
        lines.append(f"- Excel 3 sheet (có công thức động): `{xlsx_path.name}`")
    lines.append(f"- Bảng chi tiết 119 câu CSV: `{csv_path.name}`")
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return xlsx_path, csv_path, md_path


class RealASR119RegressionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.clf = HFJointIntentSlotClassifier(ROOT / "models" / "hf_joint_v3", num_threads=4)
        cls.summary = evaluate_real_asr_119(cls.clf)

    def test_dataset_has_119_vietnamese_cases_and_105_clean_asr(self):
        self.assertEqual(self.summary["n"], 119)
        self.assertEqual(self.summary["asr_ok"], 105)

    def test_clean_asr_end_to_end_is_100_percent(self):
        clean_failures = [
            f"{r['id']}: exp=({r['exp_intent']},{r['exp_action']}) got=({r['eff_intent']},{r['act_action']}) asr={r['asr_text']!r}"
            for r in self.summary["results"]
            if r["asr_match"] and not (r["eff_match"] and r["act_match"])
        ]
        self.assertEqual(clean_failures, [], "Regression on clean-ASR cases:\n" + "\n".join(clean_failures))
        self.assertEqual(self.summary["e2e_ok"], 105)

    def test_overall_accuracy_thresholds_on_119_real_asr(self):
        self.assertGreaterEqual(self.summary["pred_ok"], 114)
        self.assertGreaterEqual(self.summary["eff_ok"], 115)
        self.assertGreaterEqual(self.summary["act_ok"], 114)
        self.assertGreaterEqual(self.summary["all4_ok"], 104)

    def test_core_intent_groups_action_accuracy(self):
        by_group = {ig: [r for r in self.summary["results"] if r["intent_group"] == ig] for ig in INTENTS}
        for ig in ("greeting", "check_focus_session", "schedule_reminder", "open_question", "out_of_scope"):
            sub = by_group[ig]
            act_ok = sum(r["act_match"] for r in sub)
            self.assertEqual(act_ok, len(sub), f"Expected 100% action accuracy for {ig}, got {act_ok}/{len(sub)}")

    def test_onnx_int8_runtime_is_fast_and_torch_free(self):
        self.assertEqual(self.clf.backend, "onnx")
        self.assertNotIn("torch", sys.modules)
        self.assertLess(self.summary["mean_clf_ms"], 50.0)


if __name__ == "__main__":
    if "--report" in sys.argv:
        s = evaluate_real_asr_119()
        print_report(s)
        xlsx_p, csv_p, md_p = save_report(s)
        if xlsx_p:
            print(f"\nSaved Excel   : {xlsx_p}")
        print(f"Saved CSV     : {csv_p}")
        print(f"Saved Summary : {md_p}")
    else:
        unittest.main()
