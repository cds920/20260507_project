import datetime
import html
import io
import json
import re
import textwrap
from collections import Counter, defaultdict
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from student_view import (
    _bsr_preview_snippet,
    _build_project_pages_html,
    _build_resume_page_html,
    _portfolio_css,
)
from bsr_utils import (
    RADAR_AXES,
    extract_weak_radar_dimensions,
    generate_seuteuk_from_bsr_logs,
    generate_teacher_comprehensive_comment_draft,
    generate_teacher_learning_guidance,
    parse_reflection_record,
    get_reflection_body,
    get_reflection_meta,
    looks_like_complete_korean_utterance,
    radar_scores_from_logs,
    render_bsr_highlighted,
    resolve_google_api_key,
    summarize_logs_for_school_record,
    trim_to_last_complete_korean_sentence,
)
from backup_utils import copy_log_row, logs_to_csv_bytes, profile_to_json_bytes
from constants import DEFAULT_NCS_PROGRESS, format_ncs_unit, GLOSSARY, NCS_DB
from db import (
    STUDENT_COUNT,
    STUDENT_UIDS,
    TEACHER_UID,
    OJT_EXAM_DAYS,
    OJT_HOLIDAYS,
    DuplicateLogError,
    add_log,
    add_researcher_log,
    app_today,
    attendance_month_choices,
    board_dates_for_month,
    ojt_span_end,
    ojt_span_start,
    log_display_date,
    month_last_day,
    parse_calendar_date,
    seoul_today,
    clear_logs,
    clear_student_profile,
    delete_log,
    get_portfolio_comment,
    get_school_record,
    get_student_profile,
    list_logs,
    list_researcher_logs,
    list_user_credentials,
    list_users,
    save_portfolio_comment,
    save_school_record,
    seed_progress_if_missing,
    student_label,
    student_number,
    update_password,
)
from ui_style import P, render_password_change_expander, render_portfolio_print_button

# 종합 대시보드 Plotly 히트맵: 학생(1~10번) × NCS 핵심 단위 실습 빈도 (전자 능력단위 중심)
CORE_NCS_HEATMAP_UNITS: list[str] = [
    "전자부품장착",
    "전자회로조립",
    "전자회로설계",
    "PCB설계",
    "마이크로컨트롤러",
    "임베디드하드웨어설계",
    "센서응용",
    "산업통신",
    "통신기기하드웨어개발",
    "PLC제어",
    "인버터제어",
    "전기안전",
]


def _heatmap_frequency_matrix(_students: list[dict]) -> tuple[list[str], list[str], list[list[int]]]:
    """행: 1~10번 학생 전원, 열: 핵심 NCS 단위, 값: 해당 단위 일지 건수."""
    col_units = CORE_NCS_HEATMAP_UNITS
    row_labels: list[str] = []
    z: list[list[int]] = []
    for uid in STUDENT_UIDS:
        row_labels.append(student_label(uid))
        logs = list_logs(uid)
        counts = {u: 0 for u in col_units}
        for r in logs:
            unit = _resolve_ncs_unit(r.get("ncs_unit", "") or "")
            if unit in counts:
                counts[unit] += 1
        z.append([counts[u] for u in col_units])
    col_display = [format_ncs_unit(u) for u in col_units]
    return row_labels, col_display, z


def _student_sort_key(uid: str) -> int:
    """1번~10번 순서 정렬용 (yongsan1=1, yongsan10=10)"""
    return student_number(uid)


def _parse_log_date(val) -> datetime.date | None:
    return parse_calendar_date(val)


_KOR_DAY = ["월", "화", "수", "목", "금", "토", "일"]

_ATTENDANCE_STATUS_SUBMITTED = "제출"
_ATTENDANCE_STATUS_MISSING = "미제출"
_ATTENDANCE_STATUS_FUTURE = "-"
_ATTENDANCE_STATUS_HOLIDAY = "공휴일"
_ATTENDANCE_STATUS_EXAM = "중간고사"
_ATTENDANCE_STATUS_ABSENCE = "결석"
_ATTENDANCE_HOLIDAYS: frozenset[datetime.date] = OJT_HOLIDAYS
_ATTENDANCE_EXAM_DAYS: frozenset[datetime.date] = OJT_EXAM_DAYS
_ATTENDANCE_BOARD_START: datetime.date = ojt_span_start()
_ATTENDANCE_BOARD_END: datetime.date = ojt_span_end()

# 교사 직권 결석 처리 일지를 식별하는 특수 텍스트
ABSENCE_LOG_MARKER = "[결석처리]"


def _student_log_dates(students: list[dict]) -> list[datetime.date]:
    dates: list[datetime.date] = []
    for s in students:
        for r in list_logs(s["uid"]):
            d = _parse_log_date(r.get("date"))
            if d is not None:
                dates.append(d)
    return dates


def _attendance_month_choices(
    students: list[dict], today: datetime.date | None = None
) -> list[tuple[int, int]]:
    """조회 월 목록. 저장된 일지 날짜와 OJT 기간, 현재 월로 만든다."""
    return attendance_month_choices(_student_log_dates(students), today=today)


def _build_month_attendance(
    students: list[dict], year: int, month: int
) -> pd.DataFrame:
    """
    선택한 달의 OJT 운영 평일을 가로축, 학생을 세로축으로 하는
    제출 현황판 DataFrame. 해당 일에 일지가 있으면 '제출', 없으면 '미제출'.
    운영기간 밖 평일은 미제출로 표시하지 않되, 실제 기록이 있으면 열을 유지한다.
    일지 내용에 ``[결석처리]`` 식별 텍스트가 있으면 '결석'으로 표시한다.
    오늘 이후 미래 날짜는 '-'로 비워둔다. 우측 끝 '총 제출'은 해당 월 실제 제출 건수 합계.
    """
    extra_dates: list[datetime.date] = []
    for s in students:
        for r in list_logs(s["uid"]):
            d = _parse_log_date(r.get("date"))
            if d is not None and d.year == int(year) and d.month == int(month):
                extra_dates.append(d)
    date_list = board_dates_for_month(year, month, extra_dates=extra_dates)
    today = seoul_today()
    date_set = set(date_list)
    col_labels = [_attendance_date_label(d) for d in date_list]

    rows: list[dict] = []
    for s in students:
        uid = s["uid"]
        logs = list_logs(uid)
        per_day: dict[datetime.date, int] = defaultdict(int)
        absence_days: set[datetime.date] = set()
        for r in logs:
            d = _parse_log_date(r.get("date"))
            if d is None or d not in date_set:
                continue
            if ABSENCE_LOG_MARKER in str(r.get("bsr") or ""):
                absence_days.add(d)
            else:
                per_day[d] += 1
        row: dict[str, object] = {"학생": student_label(uid)}
        for d, lab in zip(date_list, col_labels, strict=True):
            if d > today:
                row[lab] = _ATTENDANCE_STATUS_FUTURE
            elif per_day.get(d, 0) > 0:
                row[lab] = _ATTENDANCE_STATUS_SUBMITTED
            elif d in absence_days:
                row[lab] = _ATTENDANCE_STATUS_ABSENCE
            else:
                row[lab] = _ATTENDANCE_STATUS_MISSING
        row["총 제출"] = sum(per_day.values())
        rows.append(row)

    out = pd.DataFrame(rows)
    ordered_cols = ["학생"] + col_labels + ["총 제출"]
    if out.empty:
        return pd.DataFrame(columns=ordered_cols)
    return out[ordered_cols]


def _attendance_date_label(d: datetime.date) -> str:
    return f"{d.strftime('%m.%d')}({_KOR_DAY[d.weekday()]})"


_ATTENDANCE_EXCLUDED_COLUMNS: list[str] = []


def _relabel_missing_columns(
    att_df: pd.DataFrame, days: frozenset[datetime.date], label: str
) -> pd.DataFrame:
    """지정한 날짜 열에서 미제출만 다른 상태로 바꾼다. 실제 제출·결석은 유지한다."""
    if att_df is None or att_df.empty:
        return att_df
    out = att_df.copy()
    for d in days:
        col = _attendance_date_label(d)
        if col not in out.columns:
            continue
        mask = out[col].astype(str).str.strip() == _ATTENDANCE_STATUS_MISSING
        out.loc[mask, col] = label
    return out


def _apply_attendance_holiday_rules(att_df: pd.DataFrame) -> pd.DataFrame:
    """기간 내 공휴일 열 — 미제출만 '공휴일'로 표시(제출 학생은 유지)."""
    return _relabel_missing_columns(
        att_df, _ATTENDANCE_HOLIDAYS, _ATTENDANCE_STATUS_HOLIDAY
    )


def _apply_attendance_exam_rules(att_df: pd.DataFrame) -> pd.DataFrame:
    """중간고사 열 — 미제출만 '중간고사'로 표시(제출 학생은 유지)."""
    return _relabel_missing_columns(
        att_df, _ATTENDANCE_EXAM_DAYS, _ATTENDANCE_STATUS_EXAM
    )


def _prepare_attendance_display_df(att_df: pd.DataFrame) -> pd.DataFrame:
    """현황판 표시용 — 초기 빈 날짜 열 제외 + 공휴일·중간고사 규칙 적용."""
    df = att_df.drop(columns=_ATTENDANCE_EXCLUDED_COLUMNS, errors="ignore")
    df = _apply_attendance_holiday_rules(df)
    return _apply_attendance_exam_rules(df)


def _attendance_cell_style(val: object) -> str:
    """제출 현황 셀별 대시보드 스타일(배경·글자색·정렬)."""
    base = "text-align: center; font-weight: 600; font-size: 0.88rem; letter-spacing: 0.01em;"
    v = str(val).strip()
    if v == _ATTENDANCE_STATUS_SUBMITTED:
        return f"background-color: #e8f5e9; color: #2e7d32; {base}"
    if v == _ATTENDANCE_STATUS_MISSING:
        return f"background-color: #ffebee; color: #c62828; {base}"
    if v == _ATTENDANCE_STATUS_FUTURE:
        return f"background-color: #f5f5f5; color: #9e9e9e; {base}"
    if v == _ATTENDANCE_STATUS_HOLIDAY:
        return f"background-color: #fff3e0; color: #ef6c00; {base}"
    if v == _ATTENDANCE_STATUS_EXAM:
        return f"background-color: #e3f2fd; color: #1565c0; {base}"
    if v == _ATTENDANCE_STATUS_ABSENCE:
        return f"background-color: #f3e5f5; color: #6a1b9a; {base}"
    return ""


def _style_attendance_board(att_df: pd.DataFrame):
    """Pandas Styler — 제출/미제출/미래 날짜 셀 시각화."""
    styler = att_df.style
    if hasattr(styler, "map"):
        return styler.map(_attendance_cell_style)
    return styler.applymap(_attendance_cell_style)


SUBMISSION_REMINDER_APP_URL: str = (
    "https://20260507project-8cmbt2rcdjuynff2d6rwez.streamlit.app/"
)


_ATTENDANCE_NON_DATE_COLS: frozenset[str] = frozenset({"학생", "총 제출"})


def _attendance_date_columns(att_df: pd.DataFrame) -> list[str]:
    """현황판에서 날짜 열(``05.11(월)`` 형식)만 순서대로 반환."""
    if att_df is None or att_df.empty:
        return []
    return [str(c) for c in att_df.columns if str(c) not in _ATTENDANCE_NON_DATE_COLS]


def _attendance_missing_names(att_df: pd.DataFrame, ref_col: str) -> list[str]:
    """기준 열에서 미제출인 학생 실명 목록."""
    if att_df is None or att_df.empty or ref_col not in att_df.columns:
        return []
    names: list[str] = []
    for _, row in att_df.iterrows():
        if str(row.get(ref_col, "")).strip() == _ATTENDANCE_STATUS_MISSING:
            name = str(row.get("학생", "")).strip()
            if name:
                names.append(name)
    return names


def _attendance_reminder_skip_message(ref_col: str) -> str | None:
    """미제출 알림을 만들지 않는 날이면 안내 문구를 반환한다."""
    exam_cols = {_attendance_date_label(d) for d in _ATTENDANCE_EXAM_DAYS}
    if ref_col in exam_cols:
        return (
            "선택한 날은 중간고사 기간입니다. "
            "등교만 하고 현장 출근은 없는 날이라 일지 제출 대상이 아닙니다."
        )
    holiday_cols = {_attendance_date_label(d) for d in _ATTENDANCE_HOLIDAYS}
    if ref_col in holiday_cols or seoul_today() in _ATTENDANCE_HOLIDAYS:
        return "선택한 날은 공휴일(휴무일)입니다. 쉼을 가지는 날입니다."
    return None


def _format_submission_reminder_message(missing_names: list[str]) -> str:
    """카카오톡 단톡방 붙여넣기용 미제출 안내 문구."""
    joined = ", ".join(missing_names)
    total = len(missing_names)
    return (
        "🚨 [실습 일지 제출 안내]\n"
        "오늘 실습 일지가 아직 제출되지 않았습니다.\n"
        "해당 학생들은 오늘 안으로 잊지 말고 꼭 작성해 주기 바랍니다!\n"
        "\n"
        f"📌 미제출자: {joined} (총 {total}명)\n"
        f"🔗 제출 링크: {SUBMISSION_REMINDER_APP_URL} "
    )


def _count_submissions_today(students: list[dict]) -> int:
    """오늘(앱 기준) 일지를 1건 이상 제출한 학생 수."""
    today_str = seoul_today().isoformat()
    n = 0
    for s in students:
        for r in list_logs(s["uid"]):
            if str(r.get("date") or "")[:10] == today_str:
                n += 1
                break
    return n


def _extract_keywords_from_bsr(bsr_text: str) -> tuple[list[str], list[str]]:
    """BSR 원문에서 NCS_DB·GLOSSARY 키워드 추출. (ncs_keywords, glossary_terms) 반환."""
    text = get_reflection_body(bsr_text or "")
    if not text:
        return [], []
    text_lower = text.lower()
    ncs_found: list[str] = []
    glossary_found: list[str] = []
    for unit, meta in NCS_DB.items():
        for kw in meta.get("keywords", []):
            if kw in text or (len(kw) >= 2 and kw.lower() in text_lower):
                ncs_found.append(kw)
    for term in GLOSSARY:
        if term in text:
            glossary_found.append(term)
    return ncs_found, glossary_found


def _resolve_ncs_unit(unit_or_code: str) -> str:
    """능력단위명 또는 코드를 정규 단위명으로 변환. 데이터 매칭 정확도 향상."""
    if not unit_or_code:
        return ""
    if unit_or_code in NCS_DB:
        return unit_or_code
    for u, meta in NCS_DB.items():
        if meta.get("code") == unit_or_code:
            return u
    return unit_or_code


def _filter_terms_for_unit(used_terms: list[str], unit_type: str) -> list[str]:
    """단위별 관련 키워드만 필터링."""
    sets = {
        "plc": {"래더", "PLC", "시퀀스", "로직", "접점", "모터", "입출력", "시운전"},
        "solder": {"납땜", "솔더링", "쇼트", "PCB", "극성", "저항", "콘덴서", "인두"},
        "safety": {"접지", "보호구", "LOTO", "ELB", "차단", "MCB", "메거", "절연"},
    }
    s = sets.get(unit_type, set())
    return [t for t in used_terms if t in s][:3]


def _evaluate_seungwa_reflection(bsr_logs: list[dict]) -> tuple[str, str]:
    """
    BSR 로그에서 [성과] 부분을 추출해 성찰 수준(높음/보통/낮음)을 평가.
    반환: (수준, 코멘트).
    """
    high_words = {"깨달음", "성찰", "과정", "이유", "개선", "다음에는", "배운", "어려웠던", "스스로", "이해", "알게", "생각", "판단", "고민"}
    medium_words = {"확인", "점검", "수행", "적용", "이해함", "배웠"}
    low_patterns = ["했다", "됐다", "완료", "끝냄", "했다."]

    scores: list[int] = []
    extracts: list[str] = []
    for row in bsr_logs:
        bsr = (row.get("bsr") or "").strip()
        rec = parse_reflection_record(bsr)
        seg = (
            rec.get("so_what")
            or rec.get("now_what")
            or rec.get("legacy_reflection")
            or ""
        ).strip()
        if seg:
            extracts.append(seg)
            score = 0
            seg_lower = seg.lower()
            if len(seg) >= 50:
                score += 2
            elif len(seg) >= 20:
                score += 1
            for w in high_words:
                if w in seg:
                    score += 2
                    break
            for w in medium_words:
                if w in seg:
                    score += 1
                    break
            for p in low_patterns:
                if p in seg and len(seg) < 30:
                    score -= 1
                    break
            scores.append(max(0, score))

    if not scores:
        return "—", "성찰 구간이 없어 수준을 평가할 수 없습니다."
    avg = sum(scores) / len(scores)
    if avg >= 3:
        level, comment = "높음", "학생이 과정·이유·개선점을 구체적으로 서술하여 메타인지적 성찰 수준이 높습니다."
    elif avg >= 1.5:
        level, comment = "보통", "기본적인 수행 중심 기술에 일부 성찰 요소가 포함되어 있습니다."
    else:
        level, comment = "낮음", "결과 중심의 간단한 서술 위주이며, 성찰 키워드 보완을 권장합니다."
    return level, comment


def _extract_seungwa_from_bsr(bsr_text: str) -> str:
    """BSR 텍스트에서 [성과] 구간만 추출."""
    rec = parse_reflection_record(str(bsr_text or ""))
    return (
        rec.get("now_what")
        or rec.get("so_what")
        or rec.get("legacy_reflection")
        or ""
    ).strip()


def _log_competency_scores(bsr_text: str) -> dict[str, float]:
    """BSR 텍스트에서 역량 차원 점수 추출 (구체성, 전문용어, 안전, 성찰)."""
    text = get_reflection_body(bsr_text or "").strip()
    length = min(5, max(0, (len(text) // 30) + 1))
    all_kw = set(GLOSSARY.keys())
    for meta in NCS_DB.values():
        all_kw.update(meta.get("keywords", []))
    term = min(5, max(0, sum(1 for w in all_kw if w in text) + 1))
    safety = min(5, max(0, sum(text.count(k) for k in ["안전", "접지", "감전", "보호구", "LOTO", "ELB", "차단기"]) + 1))
    high_w = ["깨달음", "성찰", "과정", "이유", "개선", "다음에는", "배운", "스스로", "이해", "알게"]
    reflection = min(5, max(0, sum(2 for w in high_w if w in text) + 1))
    return {"구체성": length, "전문용어": term, "안전": safety, "성찰": min(reflection, 5)}


def _evaluate_seungwa_level(seungwa_text: str) -> str:
    """[성과] 답변의 성찰 수준을 높음/보통/낮음으로 평가 (휴리스틱 기반)."""
    t = (seungwa_text or "").strip()
    if not t or len(t) < 5:
        return "낮음"
    # 성찰적·메타인지적 표현 (높음)
    high_keywords = ["깨달", "성찰", "과정", "이유", "개선", "다음에는", "배운 점", "어려웠던", "스스로", "생각", "이해", "교훈", "반성", "차후"]
    # 보통 수준 표현
    mid_keywords = ["확인", "점검", "수행", "완료", "작동", "연결", "설정"]
    high_cnt = sum(1 for k in high_keywords if k in t)
    mid_cnt = sum(1 for k in mid_keywords if k in t)
    length_bonus = 1 if len(t) >= 50 else (0.5 if len(t) >= 25 else 0)
    score = high_cnt * 2 + mid_cnt * 0.5 + length_bonus
    if score >= 3:
        return "높음"
    if score >= 1:
        return "보통"
    return "낮음"


def _make_seuteuk_keyword_fallback(uid: str, logs: list[dict]) -> str:
    """Gemini 세특 생성 실패 시 사용하는 키워드 기반 요약."""
    units = [_resolve_ncs_unit(row.get("ncs_unit", "")) for row in logs]
    unit_counter = Counter(u for u in units if u)
    top_unit_raw = unit_counter.most_common(1)[0][0] if unit_counter else "전자회로조립"
    top_unit_label = format_ncs_unit(top_unit_raw)
    top_units = ", ".join(f"{format_ncs_unit(u)}({c}회)" for u, c in unit_counter.most_common(3))
    total_cnt = len(logs)

    # BSR 키워드 추출은 최근 10건만 사용
    logs_for_kw = logs[:10]
    all_bsr = " ".join(get_reflection_body(r.get("bsr") or "") for r in logs_for_kw)
    ncs_kw, gl_kw = _extract_keywords_from_bsr(all_bsr)
    used_terms = list(dict.fromkeys(ncs_kw + gl_kw))[:12]

    safety_cnt = sum(_resolve_ncs_unit(r.get("ncs_unit") or "") == "전기안전" for r in logs_for_kw)
    plc_cnt = sum("PLC" in _resolve_ncs_unit(r.get("ncs_unit") or "") for r in logs_for_kw)
    solder_cnt = sum(_resolve_ncs_unit(r.get("ncs_unit") or "") == "전자부품장착" for r in logs_for_kw)

    parts: list[str] = []
    parts.append(
        f"{student_label(uid)}은(는) [{top_unit_label}] 영역을 중심으로 한 학기 동안 전공 실습에 성실히 참여하여 "
        f"{top_units} 영역에서 총 {total_cnt}회 이상의 실습 활동을 수행하였다."
    )

    plc_kw = _filter_terms_for_unit(used_terms, "plc")
    solder_kw = _filter_terms_for_unit(used_terms, "solder")
    safety_kw = _filter_terms_for_unit(used_terms, "safety")

    if plc_cnt:
        if plc_kw:
            kw_str = "·".join(plc_kw[:3])
            base = f"PLC 제어 실습에서는 {kw_str} 기기를 활용하여 래더 로직 작성·입출력 결선·시운전 등 핵심 공정을 수행하며"
        else:
            base = "PLC 제어 실습에서는 입출력 결선 및 시퀀스 제어를 단계적으로 수행하며"
        parts.append(base + " 오동작 원인을 스스로 분석하고 수정하는 경험을 쌓았다.")
    if solder_cnt:
        if solder_kw:
            kw_str = "·".join(solder_kw[:3])
            base = f"전자부품장착 실습에서는 {kw_str} 기기를 활용하여 부품 극성 확인·납땜 품질·쇼트 여부 점검 등 핵심 공정을 수행하며"
        else:
            base = "전자부품장착 관련 실습에서는 회로도에 따라 부품 극성을 확인하고 납땜 품질과 쇼트 여부를 점검하는 등"
        parts.append(base + " 기본기 향상에 노력하였다.")
    if safety_cnt:
        if safety_kw:
            kw_str = "·".join(safety_kw[:3])
            base = f"전기안전 영역에서는 {kw_str} 등 기초 안전수칙(전원 차단·보호구 착용)을 준수하며"
        else:
            base = "전기안전 영역에서는 작업 전 위험요인을 사전에 파악하고 전원 차단·보호구 착용 등"
        parts.append(base + " 위험요인을 사전에 파악하려는 태도를 보였다.")

    text = " ".join(parts)
    return textwrap.shorten(text, width=480, placeholder=" …")


def _make_seuteuk(uid: str, logs: list[dict]) -> str:
    if not logs:
        return "선택한 기간에 해당 학생의 실습 기록이 없습니다."

    api_key = resolve_google_api_key()
    gemini_text = generate_seuteuk_from_bsr_logs(
        logs, student_label(uid), api_key=api_key
    )
    if gemini_text and len(gemini_text.strip()) >= 40:
        text = re.sub(r"\s+", " ", gemini_text.strip())
        if looks_like_complete_korean_utterance(text):
            return text
        trimmed = trim_to_last_complete_korean_sentence(text)
        if trimmed and len(trimmed) >= 40:
            return trimmed
        return _make_seuteuk_keyword_fallback(uid, logs)

    return _make_seuteuk_keyword_fallback(uid, logs)


def _collect_class_overview(students: list[dict]) -> dict:
    """학급 전체 통계와 학생별 요약 데이터를 한 번에 집계."""
    logs_by_uid = {}
    all_logs_flat: list[dict] = []
    total_logs = 0
    prog_sum = 0
    prog_cnt = 0
    rows: list[dict] = []
    heat_rows: list[dict] = []
    all_units_set: set[str] = set()

    for s in students:
        uid = s["uid"]
        logs = logs_by_uid[uid] = list_logs(uid)
        total_logs += len(logs)
        all_logs_flat.extend(logs)
        prog = seed_progress_if_missing(uid, DEFAULT_NCS_PROGRESS)
        prog_sum += sum(prog.values())
        prog_cnt += len(prog)

        last_date = "—"
        if logs:
            last_date = (
                log_display_date(logs[0])
                or str(logs[0].get("date") or "").strip()[:10]
                or "—"
            )
        rows.append(
            {
                "학생": student_label(uid),
                "누적 일지 수": len(logs),
                "최근 작성일": last_date,
            }
        )
        for r in logs:
            u = _resolve_ncs_unit(r.get("ncs_unit", ""))
            if u and u != "결석처리":
                all_units_set.add(u)

    avg_prog = round(prog_sum / max(prog_cnt, 1), 1) if prog_cnt else 0
    all_units = sorted(all_units_set)
    for s in students:
        uid = s["uid"]
        logs = logs_by_uid[uid]
        counter = {u: 0 for u in all_units}
        for r in logs:
            u = _resolve_ncs_unit(r.get("ncs_unit", ""))
            if u in counter:
                counter[u] += 1
        row = {"학생": student_label(uid)}
        row.update(counter)
        heat_rows.append(row)

    df = pd.DataFrame(rows)

    return {
        "logs_by_uid": logs_by_uid,
        "all_logs_flat": all_logs_flat,
        "total_logs": total_logs,
        "avg_prog": avg_prog,
        "df_summary": df,
        "heat_rows": heat_rows,
        "all_units": all_units,
        "linked_ncs_count": len(all_units),
    }


def _style_reflection_low(row: pd.Series) -> list[str]:
    styles: list[str] = []
    for _ in row.index:
        if row.get("성찰(평균)", 99) < 2.0:
            styles.append("background-color: #fff9c4; color: #334155")
        else:
            styles.append("")
    return styles


def _render_ncs_term_growth_trend(all_logs_flat: list[dict]) -> None:
    """학급 전체 NCS 용어 변환률의 날짜별 성장 추이 라인차트."""
    with st.container(border=True):
        st.markdown(
            "<p style='font-size:1.15rem;font-weight:700;color:#0f172a;margin:0 0 0.2rem 0;"
            "letter-spacing:-0.02em;'>학급 NCS 관련 용어 사용 추이</p>",
            unsafe_allow_html=True,
        )
        st.caption("학급 실습일지에 나타난 NCS 관련 직무 용어의 사용 비율 변화를 확인합니다.")

        per_date: dict[str, list[float]] = defaultdict(list)
        for r in all_logs_flat:
            if ABSENCE_LOG_MARKER in str(r.get("bsr") or ""):
                continue
            d = str(r.get("date") or "").strip()[:10]
            if not d:
                continue
            per_date[d].append(float(r.get("ncs_term_ratio") or 0))

        if not per_date:
            st.info(
                "분석할 실습 일지가 아직 없습니다. 일지가 쌓이면 NCS 관련 용어 사용 추이가 표시됩니다.",
                icon=":material/info:",
            )
            return

        dates_sorted = sorted(per_date.keys())
        trend_df = pd.DataFrame(
            {
                "날짜": dates_sorted,
                "평균 NCS 용어 변환률(%)": [
                    round(sum(per_date[d]) / max(len(per_date[d]), 1), 1)
                    for d in dates_sorted
                ],
            }
        )
        fig_trend = px.line(
            trend_df,
            x="날짜",
            y="평균 NCS 용어 변환률(%)",
            markers=True,
            color_discrete_sequence=[P.get("primary", "#0f766e")],
        )
        fig_trend.update_traces(line=dict(width=3))
        fig_trend.update_layout(
            height=320,
            margin=dict(l=50, r=30, t=20, b=70),
            xaxis_tickangle=-45,
            yaxis=dict(range=[0, 100], title="NCS 관련 용어 사용 비율(%)"),
            paper_bgcolor="rgba(255,255,255,0)",
            plot_bgcolor="rgba(255,255,255,0)",
        )
        st.plotly_chart(fig_trend, width="stretch")
        if len(dates_sorted) >= 2:
            first_v = float(trend_df["평균 NCS 용어 변환률(%)"].iloc[0])
            last_v = float(trend_df["평균 NCS 용어 변환률(%)"].iloc[-1])
            if last_v > first_v:
                st.caption(
                    "최근 기록에서는 이전 기록보다 NCS 관련 용어 사용 비율이 높게 나타났습니다."
                )
            elif last_v < first_v:
                st.caption(
                    "최근 기록에서는 이전 기록보다 NCS 관련 용어 사용 비율이 낮게 나타났습니다."
                )


# ═══════════════════════════════════════════════════════════════════
# 탭1 · 요약: 핵심 지표 + 제출 현황 그리드
# ═══════════════════════════════════════════════════════════════════
def _render_tab_overview(students: list[dict], overview: dict) -> None:
    """[종합 현황] 탭: 제출 현황과 기록 축적을 한눈에 확인합니다."""
    all_logs_flat: list[dict] = overview["all_logs_flat"]
    total_logs: int = overview["total_logs"]
    linked_ncs_count: int = int(overview.get("linked_ncs_count") or 0)

    with st.container(border=True, key="teacher_summary"):
        heading, date = st.columns([2, 1], vertical_alignment="center")
        with heading:
            st.subheader("실습 기록 현황")
        with date:
            day = st.date_input("실습 기준일", value=seoul_today(), key="overview_day") or seoul_today()
        submitted = {s["uid"] for s in students if any(
            str(r.get("date") or "")[:10] == day.isoformat() for r in overview["logs_by_uid"][s["uid"]])}
        today_submitters = len(submitted)
        m1, m2, m3, m4 = st.columns(4)
        m4.metric("해당일 기록 없음", f"{len(students)-today_submitters}명")
        filters, search = st.columns([2, 1], vertical_alignment="bottom")
        with search:
            query = st.text_input("학생 검색", placeholder="학생 이름 검색", key="teacher_day_search").strip().casefold()
        with filters:
            status = st.segmented_control("학생별 기록 확인", ["전체", "기록 있음", "기록 없음"],
                                      default="전체", key="day_filter") or "전체"
        rows = []
        for student in students:
            uid = student["uid"]
            state = "기록 있음" if uid in submitted else "기록 없음"
            name = student_label(uid)
            if status in ("전체", state) and query in name.casefold():
                rows.append({"학생": name, "실습일 기준": state})
        if rows:
            st.dataframe(rows, hide_index=True, width="stretch", height=min(395, 39 + len(rows) * 35))
        else:
            st.caption("선택한 조건에 해당하는 학생이 없습니다.")
        with m1:
            st.metric(
                "해당일 기록 학생",
                f"{today_submitters} / {len(students)}명",
                help="선택한 실습일에 기록이 있는 학생 수",
            )
        with m2:
            st.metric(
                "누적 실습 일지",
                f"{total_logs}건",
                help="전체 학생이 저장한 일지 합계",
            )
        with m3:
            st.metric(
                "연계 능력단위",
                f"{linked_ncs_count}개",
                help="전체 학생 일지에 ncs_unit이 기록된 고유 능력단위 수",
            )

    _render_ncs_term_growth_trend(all_logs_flat)

    with st.container(border=True):
        st.subheader("제출 현황판", divider="gray")
        today = seoul_today()
        month_choices = _attendance_month_choices(students, today=today)
        month_labels = [f"{y}년 {m}월" for y, m in month_choices]
        default_label = f"{today.year}년 {today.month}월"
        if default_label not in month_labels:
            default_label = month_labels[-1]
        picked_label = st.selectbox(
            "조회 월",
            options=month_labels,
            index=month_labels.index(default_label),
            key="attendance_board_month_label",
        )
        year, month = month_choices[month_labels.index(str(picked_label))]
        st.caption(
            f"{year}년 {month}월 OJT 운영일 기준입니다. "
            "제출 · 미제출 · 결석 · 공휴일 · 중간고사 · - (미래) 상태로 표시됩니다. "
            "운영 시작 전 평일과 중간고사(10.21–10.23)는 미제출로 표시하지 않습니다."
        )
        att_df = _build_month_attendance(students, year, month)
        display_df = _prepare_attendance_display_df(att_df)
        st.dataframe(
            _style_attendance_board(display_df),
            use_container_width=True,
            hide_index=True,
            height=420,
        )

        st.markdown("##### 미제출자 알림 메시지 생성기")
        st.caption("카카오톡 단톡방에 붙여넣을 안내 문구를 생성합니다.")
        date_cols = _attendance_date_columns(display_df)
        if not date_cols:
            st.info(
                "이 달에 표시할 평일이 없습니다. 다른 달을 선택해 주세요.",
                icon=":material/info:",
            )
        else:
            reminder_default = 0
            today_lab = _attendance_date_label(today)
            if today_lab in date_cols:
                reminder_default = date_cols.index(today_lab)
            else:
                reminder_default = len(date_cols) - 1
            ref_col = st.selectbox(
                "기준 날짜 선택",
                options=date_cols,
                index=reminder_default,
                key=f"attendance_reminder_date_col_{year}_{month}",
            )
            skip_message = _attendance_reminder_skip_message(ref_col)
            if skip_message:
                st.info(
                    skip_message,
                    icon=":material/event_busy:",
                )
            else:
                missing_names = _attendance_missing_names(display_df, ref_col)
                if not missing_names:
                    st.success("선택한 날 실습 일지를 전원 제출했습니다.")
                else:
                    st.info(
                        "💡 팁: 아래 회색 박스에 마우스를 올리고, "
                        "우측 상단에 나타나는 복사 아이콘(📋)을 클릭하면 전체 내용이 복사됩니다."
                    )
                    reminder_msg = _format_submission_reminder_message(missing_names)
                    st.code(reminder_msg, language="markdown")

        _render_attendance_exception_form(students, year, month)


def _render_attendance_exception_form(
    students: list[dict], year: int, month: int
) -> None:
    """교사 직권 결석/예외 처리 — 특정 학생·날짜에 식별 가능한 예외 일지를 강제 저장."""
    month_start = datetime.date(int(year), int(month), 1)
    month_end = month_last_day(year, month)
    span_start = ojt_span_start()
    span_end = ojt_span_end()
    if month_start < span_start:
        month_start = span_start
    if month_end > span_end:
        month_end = span_end
    if month_start > month_end:
        month_start, month_end = span_start, span_end
    today = seoul_today()
    default_date = today
    if default_date < month_start:
        default_date = month_start
    if default_date > month_end:
        default_date = month_end
    with st.expander("📝 결석 및 예외 처리 (공결/병결 등)", expanded=False):
        st.caption(
            "특정 학생의 특정 날짜를 결석으로 처리합니다. 저장 시 해당 학생/날짜에 "
            "식별용 예외 일지가 1건 기록되어 현황판에 '결석'으로 표시되고, "
            "미제출 독려 명단에서 제외됩니다."
        )
        if not students:
            st.info("등록된 학생이 존재하지 않습니다.", icon=":material/info:")
            return

        target_uid = st.selectbox(
            "대상 학생",
            options=[s["uid"] for s in students],
            format_func=student_label,
            key="attendance_exception_student",
        )
        col_date, col_reason = st.columns([1, 2])
        with col_date:
            absence_date = st.date_input(
                "결석 날짜",
                value=default_date,
                min_value=month_start,
                max_value=month_end,
                key=f"attendance_exception_date_{year}_{month}",
            )
        with col_reason:
            reason = st.text_input(
                "사유 (예: 병결, 기능경기대회, 공결 등)",
                key="attendance_exception_reason",
            )

        if st.button(
            "결석 처리 저장",
            key="attendance_exception_save",
            type="primary",
            icon=":material/check_circle:",
        ):
            reason_clean = (reason or "").strip() or "사유 미입력"
            if isinstance(absence_date, datetime.date):
                date_str = absence_date.isoformat()
            else:
                date_str = str(absence_date or app_today())[:10]
            bsr_text = f"{ABSENCE_LOG_MARKER} 교사 직권 입력 - 사유: {reason_clean}"
            try:
                add_log(
                    uid=target_uid,
                    date=date_str,
                    ncs_unit="결석처리",
                    bsr=bsr_text,
                    image_note="교사 직권 결석/예외 처리",
                )
                st.success(
                    f"{student_label(target_uid)} · {date_str} 결석 처리(사유: {reason_clean})가 저장되었습니다.",
                    icon=":material/check_circle:",
                )
                st.rerun()
            except DuplicateLogError:
                st.warning(
                    "⚠️ 해당 학생·날짜에 동일한 결석 처리가 이미 저장되어 있습니다.",
                    icon=":material/warning:",
                )
            except Exception:
                st.error(
                    "일시적인 네트워크 지연이 발생했습니다. 5초 뒤에 다시 시도해 주세요."
                )


# ═══════════════════════════════════════════════════════════════════
# 대시보드 심화: 활동 요약 · 히트맵 · AI 가이드 (정밀 점검 메뉴 상단에 배치)
# ═══════════════════════════════════════════════════════════════════
def _section_activity_summary(students: list[dict], overview: dict) -> None:
    """[탭1] 학생별 활동 요약 표 + 일지 수 막대그래프."""
    df: pd.DataFrame = overview["df_summary"]

    # ─── 학생별 활동 요약 ───
    with st.container(border=True):
        st.subheader("학생별 활동 요약", divider="gray")
        st.caption("학생별 누적 실습일지 수와 최근 작성일입니다.")
        try:
            st.dataframe(df, width="stretch", hide_index=True)
        except Exception:
            st.dataframe(df, width="stretch", hide_index=True)

        if not df.empty:
            df_chart = df.copy()
            df_chart["_ord"] = (
                df_chart["학생"].str.extract(r"(\d+)", expand=False).fillna(999).astype(int)
            )
            df_chart = df_chart.sort_values("_ord", ascending=True).drop(columns=["_ord"])
            fig = px.bar(
                df_chart,
                x="학생",
                y="누적 일지 수",
                color_discrete_sequence=[P.get("primary", "#0f766e")],
                category_orders={"학생": df_chart["학생"].tolist()},
            )
            fig.update_layout(
                margin=dict(l=40, r=40, t=20, b=80),
                xaxis_tickangle=-45,
                showlegend=False,
                paper_bgcolor="rgba(255,255,255,0)",
                plot_bgcolor="rgba(255,255,255,0)",
                height=320,
            )
            st.plotly_chart(fig, width="stretch")
        else:
            st.info("작성된 실습일지가 조회되지 않았습니다.", icon=":material/info:")

def _section_job_heatmap(students: list[dict], overview: dict) -> None:
    """[탭2] 직무 도달도 히트맵 + 상세 표."""
    heat_rows: list[dict] = overview["heat_rows"]

    # ─── 직무 도달도 히트맵 ───
    with st.container(border=True):
        st.subheader("학생별 NCS 실무 경험 분포 히트맵", divider="gray")
        st.caption(
            "학생별로 각 NCS 능력단위에 연결된 실습일지의 누적 건수를 표시합니다. "
            "색이 진할수록 해당 능력단위에 연결된 실무 경험 기록이 많은 것을 의미하며, "
            "공식적인 NCS 성취도 또는 직무역량 평가 결과가 아닙니다."
        )
        h_rows, h_cols, h_z = _heatmap_frequency_matrix(students)
        fig_hm = go.Figure(
            data=go.Heatmap(
                z=h_z,
                x=h_cols,
                y=h_rows,
                colorscale=[
                    [0.0, "#f1f5f9"],
                    [0.35, "#bae6fd"],
                    [0.65, "#38bdf8"],
                    [1.0, P["primary"]],
                ],
                colorbar=dict(title="일지 수"),
                hovertemplate="학생: %{y}<br>단위: %{x}<br>실습 횟수: %{z}<extra></extra>",
            )
        )
        fig_hm.update_layout(
            margin=dict(l=100, r=40, t=20, b=120),
            xaxis_tickangle=-35,
            height=max(380, 28 * len(h_rows)),
            paper_bgcolor="rgba(255,255,255,0)",
            plot_bgcolor="rgba(255,255,255,0)",
            yaxis=dict(autorange="reversed"),
        )
        st.plotly_chart(fig_hm, width="stretch")

        with st.expander("그 외 NCS 단위까지 포함한 상세 표", expanded=False):
            if heat_rows:
                heat_df = pd.DataFrame(heat_rows).set_index("학생")
                heat_df = heat_df.rename(columns={c: format_ncs_unit(c) for c in heat_df.columns})
                try:
                    from matplotlib.colors import LinearSegmentedColormap

                    _cmap = LinearSegmentedColormap.from_list(
                        "ncs_accent",
                        ["#f8fafc", P["accent_soft"], P["accent"], P["primary"]],
                        N=128,
                    )
                    styled = heat_df.style.background_gradient(cmap=_cmap, axis=None)
                    st.dataframe(styled, width="stretch")
                except Exception:
                    st.dataframe(heat_df, width="stretch")
            else:
                st.caption("아직 일지에 기록된 NCS 단위가 없습니다.")

def _section_ai_teaching_guide(students: list[dict]) -> None:
    """[탭3] 레이더 점수 + 약점 자동 추출 + Gemini 교수학습 가이드."""
    # ─── 약점 자동 추출 + AI 가이드 ───
    with st.container(border=True):
        st.subheader("AI 기반 교수학습 가이드", divider="gray")
        st.caption(
            "일지 키워드 기반 레이더(설계·제작·계측·제어·안전)로 전원 점수를 집계하고, "
            "30점 미만이거나 나머지 네 영역 평균 대비 20% 이상 낮은 축을 자동 추출합니다."
        )
        radar_rows: list[dict] = []
        flag_cases: list[dict] = []
        for s in students:
            uid = s["uid"]
            logs = list_logs(uid)
            axes, vals = radar_scores_from_logs(logs)
            row: dict = {"학생": student_label(uid), "uid": uid}
            for a, v in zip(axes, vals):
                row[a] = v
            radar_rows.append(row)
            for w in extract_weak_radar_dimensions(vals):
                flag_cases.append(
                    {
                        "student_label": student_label(uid),
                        "uid": uid,
                        "axis": w["axis"],
                        "reason": w["reason"],
                        "value": round(float(w["value"]), 2),
                        "others_avg": round(float(w["others_avg"]), 2),
                        "scores": dict(zip(axes, [round(float(x), 2) for x in vals])),
                    }
                )
        if radar_rows:
            tbl_radar = pd.DataFrame(radar_rows)
            st.markdown("**전체 학생 레이더 점수**")
            st.dataframe(tbl_radar, width="stretch", hide_index=True)
            plot_df = tbl_radar.set_index("학생")[RADAR_AXES]
            fig_radar = px.imshow(
                plot_df,
                labels={"x": "역량 축", "y": "학생", "color": "점수"},
                aspect="auto",
                color_continuous_scale="Blues",
                zmin=0,
                zmax=100,
            )
            fig_radar.update_layout(height=max(240, min(520, 32 * len(plot_df))))
            st.plotly_chart(fig_radar, width="stretch")
        else:
            st.info("등록된 학생이 없어 레이더 데이터를 표시할 수 없습니다.", icon=":material/info:")

        if flag_cases:
            st.markdown("**자동 추출: 지도가 필요한 약점 축**")
            disp_weak = pd.DataFrame(
                [
                    {
                        "학생": c["student_label"],
                        "uid": c["uid"],
                        "약점 축": c["axis"],
                        "사유": c["reason"],
                        "점수": c["value"],
                        "타 영역 평균": c["others_avg"],
                    }
                    for c in flag_cases
                ]
            )
            st.dataframe(disp_weak, width="stretch", hide_index=True)
            api_k = resolve_google_api_key()
            if not api_k:
                st.warning(
                    "Gemini 가이드 생성을 위해 `.streamlit/secrets.toml`에 `GOOGLE_API_KEY`를 설정하시기 바랍니다.",
                    icon=":material/key:",
                )
            if st.button(
                "Gemini 교수학습 가이드 생성",
                key="teacher_radar_guidance_btn",
                icon=":material/auto_awesome:",
            ):
                with st.spinner("교수학습 가이드를 생성하는 중입니다..."):
                    guide = generate_teacher_learning_guidance(flag_cases, api_key=api_k)
                if guide:
                    st.markdown(guide)
                else:
                    st.warning(
                        "가이드 생성에 실패하였습니다. API 키 또는 할당량을 확인해 주십시오.",
                        icon=":material/warning:",
                    )
        else:
            st.success(
                "자동 추출 기준에 해당하는 약점 축이 존재하지 않습니다.",
                icon=":material/check_circle:",
            )


def _log_sort_key_asc(row: dict) -> tuple[datetime.date, int]:
    d = _parse_log_date(row.get("date"))
    if d is None:
        return datetime.date(2099, 12, 31), int(row.get("id") or 0)
    return d, int(row.get("id") or 0)


def _journal_expander_title(row: dict) -> str:
    """날짜 + 핵심 성과(또는 대체 요약) — Expander 라벨."""
    date_s = str(row.get("date") or "—")
    seungwa = _extract_seungwa_from_bsr(str(row.get("bsr") or ""))
    one_line = seungwa.replace("\n", " ").strip()
    if one_line:
        head = textwrap.shorten(one_line, width=48, placeholder="…")
        return f"{date_s} · 핵심 성과: {head}"
    ncs = format_ncs_unit(_resolve_ncs_unit(row.get("ncs_unit", "") or ""))
    snip = _bsr_preview_snippet(row.get("bsr") or "", max_len=36)
    if ncs and snip:
        return f"{date_s} · {ncs} — {snip}"
    if ncs:
        return f"{date_s} · {ncs}"
    return f"{date_s} · 실습 일지"


def _journal_checkbox_key(uid: str, log_id: int | str) -> str:
    return f"teacher_journal_chk_{uid}_{log_id}"


def _log_checkboxes_dict_key(uid: str, log_id: int) -> str:
    return f"{uid}_{log_id}"


def _init_journal_select_state() -> None:
    if "select_all_logs" not in st.session_state:
        st.session_state.select_all_logs = False
    if "log_checkboxes" not in st.session_state:
        st.session_state.log_checkboxes = {}


def _collect_journal_log_ids(sorted_logs: list[dict]) -> list[int]:
    log_ids: list[int] = []
    for row in sorted_logs:
        try:
            lid = int(row.get("id") or 0)
        except (TypeError, ValueError):
            continue
        if lid > 0:
            log_ids.append(lid)
    return log_ids


def _sync_journal_checkbox_states(uid: str, log_ids: list[int]) -> None:
    """개별 체크박스 위젯 키와 log_checkboxes·select_all_logs 동기화."""
    _init_journal_select_state()
    for lid in log_ids:
        cb_key = _journal_checkbox_key(uid, lid)
        dict_key = _log_checkboxes_dict_key(uid, lid)
        if cb_key in st.session_state:
            st.session_state.log_checkboxes[dict_key] = bool(st.session_state[cb_key])
        elif dict_key in st.session_state.log_checkboxes:
            st.session_state[cb_key] = st.session_state.log_checkboxes[dict_key]
    if log_ids:
        st.session_state.select_all_logs = all(
            st.session_state.log_checkboxes.get(_log_checkboxes_dict_key(uid, lid), False)
            for lid in log_ids
        )


def _on_toggle_select_all_logs(uid: str, log_ids: list[int]) -> None:
    """전체 선택/해제 토글 — log_checkboxes와 각 체크박스 위젯 키를 일괄 갱신."""
    _init_journal_select_state()
    new_val = not st.session_state.select_all_logs
    st.session_state.select_all_logs = new_val
    for lid in log_ids:
        dict_key = _log_checkboxes_dict_key(uid, lid)
        st.session_state.log_checkboxes[dict_key] = new_val
        st.session_state[_journal_checkbox_key(uid, lid)] = new_val


def _selected_journal_ids(uid: str, logs: list[dict]) -> list[int]:
    """체크박스로 선택된 일지 ID 목록."""
    selected: list[int] = []
    for row in logs:
        try:
            lid = int(row.get("id") or 0)
        except (TypeError, ValueError):
            continue
        if lid <= 0:
            continue
        if st.session_state.get(_journal_checkbox_key(uid, lid), False):
            selected.append(lid)
    return selected


def _render_journal_expander_body(row: dict) -> None:
    """일지 Expander 내부 본문."""
    ncs_d = format_ncs_unit(_resolve_ncs_unit(row.get("ncs_unit", "") or ""))
    st.caption(f"NCS 능력단위: {ncs_d or '—'}")
    if row.get("image_note"):
        st.markdown(f"**증거 사진 메모**  \n{html.escape(str(row['image_note']))}")
    bsr_html = render_bsr_highlighted(get_reflection_body(str(row.get("bsr") or "")))
    st.markdown(
        f"<div class='report-card-inner'>{bsr_html}</div>",
        unsafe_allow_html=True,
    )


def _render_teacher_journal_list_bulk_delete(uid: str, sorted_logs: list[dict]) -> None:
    """체크박스 + Expander 목록 및 선택 일괄 삭제(재확인 포함)."""
    pending_key = f"_tch_journal_bulk_pending_{uid}"
    _init_journal_select_state()
    log_ids = _collect_journal_log_ids(sorted_logs)
    _sync_journal_checkbox_states(uid, log_ids)

    st.markdown(
        "**일지 선택 삭제** · 체크한 일지만 일괄 삭제할 수 있습니다. 삭제 후에는 복구되지 않습니다."
    )

    select_all_label = (
        "☐ 전체 해제" if st.session_state.select_all_logs else "☑️ 전체 선택"
    )
    btn_sel, btn_del = st.columns(2)
    with btn_sel:
        st.button(
            select_all_label,
            key=f"teacher_journal_select_all_{uid}",
            width="stretch",
            disabled=not log_ids,
            on_click=_on_toggle_select_all_logs,
            args=(uid, log_ids),
        )
    with btn_del:
        delete_clicked = st.button(
            "🗑️ 선택된 일지 삭제",
            key=f"teacher_journal_bulk_del_btn_{uid}",
            width="stretch",
            icon=":material/delete:",
        )
    if delete_clicked:
        selected_ids = _selected_journal_ids(uid, sorted_logs)
        if not selected_ids:
            st.warning("삭제할 일지를 먼저 선택해 주세요.")
        else:
            st.session_state[pending_key] = selected_ids
            st.rerun()

    pending_ids: list[int] | None = st.session_state.get(pending_key)
    if pending_ids:
        st.error("⚠️ 정말 삭제하시겠습니까? 삭제 후에는 복구할 수 없습니다.")
        conf_a, conf_b = st.columns(2)
        with conf_a:
            if st.button(
                "✅ 최종 삭제 확인",
                key=f"teacher_journal_bulk_confirm_{uid}",
                type="primary",
                width="stretch",
            ):
                deleted = 0
                for lid in pending_ids:
                    delete_log(uid, int(lid))
                    deleted += 1
                st.session_state.pop(pending_key, None)
                for lid in pending_ids:
                    st.session_state.pop(_journal_checkbox_key(uid, lid), None)
                    st.session_state.log_checkboxes.pop(
                        _log_checkboxes_dict_key(uid, lid), None
                    )
                st.session_state.select_all_logs = False
                st.success(f"선택한 실습 일지 {deleted}건을 삭제했습니다.", icon=":material/check_circle:")
                st.rerun()
        with conf_b:
            if st.button(
                "❌ 취소",
                key=f"teacher_journal_bulk_cancel_{uid}",
                width="stretch",
            ):
                st.session_state.pop(pending_key, None)
                st.rerun()

    for row in sorted_logs:
        try:
            lid = int(row.get("id") or 0)
        except (TypeError, ValueError):
            lid = 0
        label = _journal_expander_title(row)
        col_cb, col_exp = st.columns([1, 9], gap="small")
        with col_cb:
            cb_key = _journal_checkbox_key(uid, lid)
            dict_key = _log_checkboxes_dict_key(uid, lid)
            if dict_key in st.session_state.log_checkboxes:
                st.session_state[cb_key] = st.session_state.log_checkboxes[dict_key]
            checked = st.checkbox(
                "선택",
                key=cb_key,
                label_visibility="collapsed",
            )
            st.session_state.log_checkboxes[dict_key] = checked
        with col_exp:
            with st.expander(label, expanded=False):
                _render_journal_expander_body(row)

    if log_ids:
        st.session_state.select_all_logs = all(
            st.session_state.log_checkboxes.get(_log_checkboxes_dict_key(uid, x), False)
            for x in log_ids
        )


def _teacher_pf_sel_key(uid: str, log_id: int | str) -> str:
    return f"t_port_sel_{uid}_{log_id}"


def _teacher_pf_log_checkboxes_dict_key(uid: str, log_id: int) -> str:
    return f"pf_{uid}_{log_id}"


def _init_teacher_pf_select_state() -> None:
    if "teacher_pf_select_all" not in st.session_state:
        st.session_state.teacher_pf_select_all = False
    if "teacher_pf_log_checkboxes" not in st.session_state:
        st.session_state.teacher_pf_log_checkboxes = {}


def _collect_teacher_pf_log_ids(logs: list[dict]) -> list[int]:
    log_ids: list[int] = []
    for row in logs:
        try:
            lid = int(row.get("id") or 0)
        except (TypeError, ValueError):
            continue
        if lid > 0:
            log_ids.append(lid)
    return log_ids


def _sync_teacher_pf_checkbox_states(uid: str, log_ids: list[int]) -> None:
    """포트폴리오 수록 체크박스 ↔ teacher_pf_log_checkboxes·teacher_pf_select_all 동기화."""
    _init_teacher_pf_select_state()
    for lid in log_ids:
        cb_key = _teacher_pf_sel_key(uid, lid)
        dict_key = _teacher_pf_log_checkboxes_dict_key(uid, lid)
        if cb_key in st.session_state:
            st.session_state.teacher_pf_log_checkboxes[dict_key] = bool(st.session_state[cb_key])
        elif dict_key in st.session_state.teacher_pf_log_checkboxes:
            st.session_state[cb_key] = st.session_state.teacher_pf_log_checkboxes[dict_key]
    if log_ids:
        st.session_state.teacher_pf_select_all = all(
            st.session_state.teacher_pf_log_checkboxes.get(
                _teacher_pf_log_checkboxes_dict_key(uid, lid), False
            )
            for lid in log_ids
        )


def _on_toggle_teacher_pf_select_all(uid: str, log_ids: list[int]) -> None:
    """교사 포트폴리오 수록 항목 전체 선택/해제."""
    _init_teacher_pf_select_state()
    new_val = not st.session_state.teacher_pf_select_all
    st.session_state.teacher_pf_select_all = new_val
    for lid in log_ids:
        dict_key = _teacher_pf_log_checkboxes_dict_key(uid, lid)
        st.session_state.teacher_pf_log_checkboxes[dict_key] = new_val
        st.session_state[_teacher_pf_sel_key(uid, lid)] = new_val


def _render_tab_student_journals(students: list[dict]) -> None:
    """[학생별 상세보기] 탭: 선택 학생 일지를 날짜순·Expander로 정리."""
    with st.container(border=True):
        st.subheader("학생별 실습일지 목록", divider="gray")
        st.caption(
            "조회할 학생을 선택해 주십시오. 선택된 학생이 작성한 일지만 오래된 날짜부터 순서대로 조회되었습니다. "
            "항목 제목을 누르면 상세 내용이 펼쳐집니다."
        )
        if not students:
            st.info("등록된 학생이 조회되지 않았습니다.", icon=":material/info:")
            return
        sel_uid = st.selectbox(
            "조회할 학생",
            options=[s["uid"] for s in students],
            format_func=student_label,
            key="teacher_tab2_student_logs",
        )
        logs = list_logs(sel_uid)
        sorted_logs = sorted(logs, key=_log_sort_key_asc)
        if not sorted_logs:
            st.info(
                "선택한 학생의 저장된 실습일지가 조회되지 않았습니다.",
                icon=":material/info:",
            )
            return
        st.success(
            f"총 {len(sorted_logs)}건의 일지가 날짜순으로 조회되었습니다.",
            icon=":material/check_circle:",
        )

        _render_teacher_journal_list_bulk_delete(sel_uid, sorted_logs)


def _render_tab_data_administration(students: list[dict]) -> None:
    """[데이터 행정] 탭: 일괄 내보내기, 시스템 초기화 안내, 연구자 로그."""
    with st.container(border=True):
        st.subheader("연구·행정 데이터 일괄 내보내기", divider="gray")
        st.caption(
            "일지별 증거 사진 메모, 학생 성찰(What–So What–Now What), 휴리스틱 역량 점수, 교사 확정 종합의견을 "
            "CSV 또는 Excel 파일로 내려받으실 수 있습니다. 저장 위치와 개인정보 취급 규정을 확인해 주십시오."
        )
        export_rows: list[dict[str, object]] = []
        for s in students:
            suid = s["uid"]
            pc_row = get_portfolio_comment(suid)
            t_teacher = (pc_row.get("comment_text") or "") if pc_row else ""
            t_conf = "Y" if (pc_row and int(pc_row.get("is_confirmed") or 0)) else "N"
            for row in list_logs(suid):
                bsr_t = str(row.get("bsr") or "")
                scores = _log_competency_scores(bsr_t)
                meta_obj = get_reflection_meta(bsr_t)
                export_rows.append(
                    {
                        "학생UID": suid,
                        "일지ID": row.get("id", ""),
                        "날짜": row.get("date", ""),
                        "NCS단위": row.get("ncs_unit", ""),
                        "증거사진_메모": row.get("image_note") or "",
                        "학생성찰": get_reflection_body(bsr_t),
                        "성찰메타_JSON": json.dumps(meta_obj, ensure_ascii=False) if meta_obj else "",
                        "AI분석_역량점수_JSON": json.dumps(scores, ensure_ascii=False),
                        "교사최종의견": t_teacher,
                        "교사의견_확정여부": t_conf,
                    }
                )
        if export_rows:
            df_exp = pd.DataFrame(export_rows)
            csv_bytes = df_exp.to_csv(index=False).encode("utf-8-sig")
            c_dl1, c_dl2 = st.columns(2)
            with c_dl1:
                st.download_button(
                    "CSV 다운로드 (UTF-8 BOM, Excel 호환)",
                    data=csv_bytes,
                    file_name="research_validity_export.csv",
                    mime="text/csv",
                    key="research_validity_csv_tab3",
                    width="stretch",
                    icon=":material/download:",
                )
            with c_dl2:
                try:
                    buf = io.BytesIO()
                    with pd.ExcelWriter(buf, engine="openpyxl") as wr:
                        df_exp.to_excel(wr, index=False, sheet_name="data")
                    st.download_button(
                        "Excel 다운로드 (.xlsx)",
                        data=buf.getvalue(),
                        file_name="research_validity_export.xlsx",
                        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                        key="research_validity_xlsx_tab3",
                        width="stretch",
                        icon=":material/download:",
                    )
                except Exception:
                    st.caption(
                        "Excel 형식으로 저장하시려면 `openpyxl` 패키지 설치 여부를 확인해 주십시오."
                    )
        else:
            st.info(
                "내보낼 실습일지가 조회되지 않았습니다. 데이터 존재 여부를 확인해 주십시오.",
                icon=":material/info:",
            )

    with st.container(border=True):
        st.subheader("시스템 초기화 (실습 일지)", divider="gray")
        st.warning(
            "실습 일지를 삭제하면 복구할 수 없습니다. 실행 전에 반드시 [데이터 일괄 내보내기]로 백업하시기 바랍니다.",
            icon=":material/warning:",
        )
        st.caption(
            "학생 본인은 [실습 이력 관리] 화면 상단에서도 일지를 삭제할 수 있습니다. "
            "교사 화면에서는 선택 학생 또는 전체 학생에 대해 일괄 삭제를 수행하실 수 있습니다."
        )
        if students:
            clear_one = st.selectbox(
                "초기화 대상 학생 (개별)",
                options=[s["uid"] for s in students],
                format_func=student_label,
                key="teacher_clear_logs_one_student",
            )
            agree_one = st.checkbox(
                "선택한 학생의 모든 실습 일지를 삭제함에 동의합니다.",
                key="teacher_clear_one_agree",
            )
            if st.button(
                "삭제 확인 화면 열기 (선택 학생 전체)",
                key="teacher_clear_one_btn",
                disabled=not agree_one,
                icon=":material/warning:",
            ):
                rows_snap = [copy_log_row(r) for r in list_logs(clear_one)]
                st.session_state["_tch_dlg_clear_one"] = {"uid": clear_one, "rows": rows_snap}
                st.rerun()

            st.divider()
            st.markdown("**전체 학생 일괄 삭제**")
            agree_all_a = st.checkbox(
                "전체 학생의 실습 일지를 삭제함에 동의합니다.",
                key="teacher_clear_all_agree_a",
            )
            agree_all_b = st.checkbox(
                "삭제된 데이터는 복구할 수 없음을 확인하였습니다.",
                key="teacher_clear_all_agree_b",
            )
            if st.button(
                "삭제 확인 화면 열기 (전체 학생)",
                key="teacher_clear_all_btn",
                disabled=not (agree_all_a and agree_all_b),
                icon=":material/warning:",
            ):
                snap: dict[str, list[dict[str, Any]]] = {}
                for s in students:
                    su = s["uid"]
                    snap[su] = [copy_log_row(r) for r in list_logs(su)]
                st.session_state["_tch_dlg_clear_all"] = snap
                st.rerun()

    with st.container(border=True):
        st.subheader("학생 이력서·표지 데이터 삭제", divider="gray")
        st.caption(
            "이력서 관리 화면에 저장된 **표지·학력·경력 등**만 삭제합니다. "
            "실습 일지는 위 메뉴 또는 [학생별 실습일지 목록]에서 따로 삭제하세요."
        )
        if students:
            prof_uid = st.selectbox(
                "이력서 데이터를 비울 학생",
                options=[s["uid"] for s in students],
                format_func=student_label,
                key="teacher_clear_profile_student",
            )
            agree_prof = st.checkbox(
                "선택 학생의 저장된 이력서(DB)를 삭제함에 동의합니다.",
                key="teacher_clear_profile_agree",
            )
            if st.button(
                "삭제 확인 화면 열기 (이력서)",
                key="teacher_clear_profile_btn",
                disabled=not agree_prof,
                icon=":material/warning:",
            ):
                st.session_state["_tch_dlg_profile"] = prof_uid
                st.rerun()

    with st.container(border=True):
        st.subheader("연구자 성찰 로그", divider="gray")
        st.caption(
            "지도 경험과 지원 효과를 기록하시면 질적 연구 데이터로 활용하실 수 있습니다."
        )
        with st.form(key="researcher_log_form_tab3", clear_on_submit=True):
            r_date = st.date_input(
                "기록일",
                value=seoul_today(),
                min_value=_ATTENDANCE_BOARD_START,
                max_value=max(
                    _ATTENDANCE_BOARD_END,
                    seoul_today() + datetime.timedelta(days=14),
                ),
                key="researcher_log_date_tab3",
            )
            r_note = st.text_area(
                "성찰 내용 (지도 경험, 지원 효과, 발견된 패턴 등)",
                placeholder="예: 오늘 해당 학생의 So What 서술이 전주보다 구체적이었음. Now What에서 다음 실습 적용이 드러남.",
                height=120,
                key="researcher_log_note_tab3",
            )
            if st.form_submit_button("연구자 로그 저장", icon=":material/save:"):
                if r_note and r_note.strip():
                    add_researcher_log(log_date=str(r_date), note=r_note.strip())
                    st.success(
                        "연구자 성찰 로그가 저장되었습니다.",
                        icon=":material/check_circle:",
                    )
                else:
                    st.warning(
                        "성찰 내용을 입력해 주십시오.",
                        icon=":material/warning:",
                    )
        r_logs = list_researcher_logs()
        if r_logs:
            with st.expander(
                "저장된 연구자 로그 보기",
                expanded=False,
                icon=":material/history:",
            ):
                for r in r_logs[:20]:
                    st.markdown(f"**{r.get('log_date', '')}**")
                    st.write((r.get("note") or "").replace("\n", " "))
                    st.divider()


# ═══════════════════════════════════════════════════════════════════
# 메뉴 2. 실습 일지 정밀 점검
# ═══════════════════════════════════════════════════════════════════
def _section_growth_comparison(students: list[dict]) -> None:
    """[탭2] 최초 3개 vs 최근 3개 일지 역량 레이더 비교."""
    # ─── 역량 성장 비교 ───
    with st.container(border=True):
        st.subheader("역량 성장 비교 (스캐폴딩 효과)", divider="gray")
        st.caption("최초 3개 일지와 최근 3개 일지를 비교하여 성찰의 성장을 시각화합니다.")
        if students:
            radar_uid = st.selectbox(
                "학생 선택",
                options=[s["uid"] for s in students],
                format_func=student_label,
                key="radar_student",
            )
            radar_logs = list_logs(radar_uid)
            if len(radar_logs) >= 2:
                reversed_logs = list(reversed(radar_logs))
                first3 = reversed_logs[:3]
                recent3 = radar_logs[:3]
                dims = ["구체성", "전문용어", "안전", "성찰"]

                def avg_scores(log_list):
                    if not log_list:
                        return [0] * 4
                    by_dim = {d: [] for d in dims}
                    for row in log_list:
                        s = _log_competency_scores(row.get("bsr") or "")
                        for d in dims:
                            by_dim[d].append(s.get(d, 0))
                    return [sum(by_dim[d]) / max(len(by_dim[d]), 1) for d in dims]

                first_vals = avg_scores(first3)
                recent_vals = avg_scores(recent3)
                fig_radar = go.Figure()
                fig_radar.add_trace(
                    go.Scatterpolar(
                        r=first_vals + [first_vals[0]],
                        theta=dims + [dims[0]],
                        fill="toself",
                        name="최초 3개 일지",
                        line={"color": P.get("accent", "#14b8a6")},
                    )
                )
                fig_radar.add_trace(
                    go.Scatterpolar(
                        r=recent_vals + [recent_vals[0]],
                        theta=dims + [dims[0]],
                        fill="toself",
                        name="최근 3개 일지",
                        line={"color": P.get("primary", "#0f766e")},
                    )
                )
                fig_radar.update_layout(
                    polar={"radialaxis": {"visible": True, "range": [0, 5]}},
                    showlegend=True,
                    height=400,
                    margin=dict(l=80, r=80),
                )
                st.plotly_chart(fig_radar, width="stretch")
            else:
                st.info(
                    "역량 성장 비교는 일지가 2건 이상 저장된 경우에 표시됩니다.",
                    icon=":material/info:",
                )

def _section_ncs_term_growth(students: list[dict]) -> None:
    """[탭2] 선택 학생의 NCS 전문 용어 사용 성장 분석 (추이 + Top10 + 자동 코멘트)."""
    with st.container(border=True):
        st.subheader("NCS 관련 용어 사용 분석", divider="gray")
        st.caption(
            "선택한 학생의 실습일지에 나타난 NCS 관련 직무 용어의 사용 추이를 확인합니다."
        )
        if not students:
            st.info("분석할 학생 데이터가 조회되지 않았습니다.", icon=":material/info:")
            return

        sel_uid = st.selectbox(
            "학생 선택",
            options=[s["uid"] for s in students],
            format_func=student_label,
            key="ncs_growth_student",
        )
        logs = list_logs(sel_uid)
        valid = [
            r for r in logs if ABSENCE_LOG_MARKER not in str(r.get("bsr") or "")
        ]
        if not valid:
            st.info(
                "선택한 학생의 분석 가능한 실습 일지가 아직 없습니다.",
                icon=":material/info:",
            )
            return

        # 일지별 사용 용어 집계 (날짜·용어수·변환률)
        term_counter: Counter = Counter()
        per_date_terms: dict[str, list[int]] = defaultdict(list)
        per_date_ratio: dict[str, list[float]] = defaultdict(list)
        for r in valid:
            d = str(r.get("date") or "").strip()[:10]
            if not d:
                continue
            bsr = get_reflection_body(str(r.get("bsr") or ""))
            ncs_found, gloss_found = _extract_keywords_from_bsr(bsr)
            uniq_terms = set(ncs_found) | set(gloss_found)
            term_counter.update(uniq_terms)
            per_date_terms[d].append(len(uniq_terms))
            per_date_ratio[d].append(float(r.get("ncs_term_ratio") or 0))

        dates_sorted = sorted(per_date_terms.keys())
        trend_df = pd.DataFrame(
            {
                "날짜": dates_sorted,
                "사용 전문 용어 수": [
                    round(sum(per_date_terms[d]) / max(len(per_date_terms[d]), 1), 1)
                    for d in dates_sorted
                ],
                "NCS 용어 변환률(%)": [
                    round(sum(per_date_ratio[d]) / max(len(per_date_ratio[d]), 1), 1)
                    for d in dates_sorted
                ],
            }
        )

        # ── 1) 시계열 추이 차트 ──
        st.markdown(
            "<p style='font-weight:700;color:#0f172a;margin:0.4rem 0 0.2rem 0;'>"
            "① NCS 관련 용어 사용 추이</p>",
            unsafe_allow_html=True,
        )
        fig_trend = px.line(
            trend_df,
            x="날짜",
            y="사용 전문 용어 수",
            markers=True,
            color_discrete_sequence=[P.get("primary", "#0f766e")],
        )
        fig_trend.update_traces(line=dict(width=3))
        fig_trend.update_layout(
            height=300,
            margin=dict(l=50, r=30, t=20, b=70),
            xaxis_tickangle=-45,
            yaxis=dict(title="일지당 평균 용어 수", rangemode="tozero"),
            paper_bgcolor="rgba(255,255,255,0)",
            plot_bgcolor="rgba(255,255,255,0)",
        )
        st.plotly_chart(fig_trend, width="stretch")

        # ── 2) 주요 사용 용어 Top 10 ──
        st.markdown(
            "<p style='font-weight:700;color:#0f172a;margin:1rem 0 0.2rem 0;'>"
            "② 한 학기 주요 사용 용어 Top 10</p>",
            unsafe_allow_html=True,
        )
        top_terms = term_counter.most_common(10)
        if top_terms:
            badge_html = " ".join(
                "<span style='display:inline-block;background:#e8f5f3;color:#0f766e;"
                "border:1px solid #99f6e4;border-radius:999px;padding:0.2rem 0.7rem;"
                "margin:0.15rem;font-size:0.85rem;font-weight:600;'>"
                f"{html.escape(str(term))} · {cnt}회</span>"
                for term, cnt in top_terms
            )
            st.markdown(
                f"<div style='line-height:2.0;'>{badge_html}</div>",
                unsafe_allow_html=True,
            )
            rank_df = pd.DataFrame(
                {"용어": [t for t, _ in top_terms], "사용 횟수": [c for _, c in top_terms]}
            )
            fig_rank = px.bar(
                rank_df,
                x="사용 횟수",
                y="용어",
                orientation="h",
                color="사용 횟수",
                color_continuous_scale="Teal",
            )
            fig_rank.update_layout(
                height=340,
                margin=dict(l=10, r=20, t=10, b=10),
                yaxis=dict(autorange="reversed", title=""),
                coloraxis_showscale=False,
                paper_bgcolor="rgba(255,255,255,0)",
                plot_bgcolor="rgba(255,255,255,0)",
            )
            st.plotly_chart(fig_rank, width="stretch")
        else:
            st.caption("아직 추출된 전문 용어가 없습니다.")

        # ── 3) 용어 사용량에 대한 기술적 요약 ──
        if len(valid) >= 2:
            half = max(1, len(valid) // 2)
            logs_asc = sorted(
                valid, key=lambda r: str(r.get("date") or "")[:10]
            )

            def _avg_terms(rows: list[dict]) -> float:
                if not rows:
                    return 0.0
                tot = 0
                for r in rows:
                    nf, gf = _extract_keywords_from_bsr(str(r.get("bsr") or ""))
                    tot += len(set(nf) | set(gf))
                return tot / len(rows)

            early_avg = _avg_terms(logs_asc[:half])
            late_avg = _avg_terms(logs_asc[-half:])
            if late_avg > early_avg:
                st.caption(
                    "최근 기록에서는 이전 기록보다 NCS 관련 용어 사용 비율이 높게 나타났습니다."
                )
            elif late_avg < early_avg:
                st.caption(
                    "최근 기록에서는 이전 기록보다 NCS 관련 용어 사용 비율이 낮게 나타났습니다."
                )


def _section_bsr_detail(students: list[dict]) -> None:
    """[탭3] 선택 일지의 BSR 구간 시각화."""
    # ─── BSR 구조화 상세 ───
    with st.container(border=True):
        st.subheader("학생별 실습일지 성찰 상세", divider="gray")
        st.caption("What? · So What? · Now What? (이전 일지는 배경·해결·성과 형식으로 표시됩니다.)")
        if students:
            t_uid = st.selectbox(
                "학생 선택",
                options=[s["uid"] for s in students],
                format_func=student_label,
                key="bsr_student_select",
            )
            t_logs = list_logs(t_uid)
            if t_logs:
                t_detail_opts = [
                    (
                        r.get("id"),
                        f"#{r.get('id')} [{r.get('date','')}] {format_ncs_unit(r.get('ncs_unit',''))}",
                    )
                    for r in t_logs
                ]
                t_sel_id = st.selectbox(
                    "일지 선택",
                    options=[o[0] for o in t_detail_opts],
                    format_func=lambda x: next((o[1] for o in t_detail_opts if o[0] == x), str(x)),
                    key="bsr_log_select",
                )
                t_row = next((r for r in t_logs if r.get("id") == t_sel_id), None)
                if t_row and t_row.get("bsr"):
                    bsr_html = render_bsr_highlighted(get_reflection_body(str(t_row["bsr"])))
                    st.markdown(
                        f"<div class='report-card-inner'>{bsr_html}</div>",
                        unsafe_allow_html=True,
                    )
            else:
                st.info(
                    "선택한 학생의 저장된 실습일지가 조회되지 않았습니다.",
                    icon=":material/info:",
                )

def _section_reflection_keywords(overview: dict) -> None:
    """[탭2] 성찰 키워드 타임라인 + 날짜별 빈도."""
    all_logs_flat: list[dict] = overview["all_logs_flat"]

    # ─── 성찰 키워드 분석 ───
    with st.container(border=True):
        st.subheader("성찰 관련 키워드 사용 분석", divider="gray")
        REFLECTION_KEYWORDS = [
            "깨달음", "해결", "다음에는", "배운", "이해", "개선",
            "어려웠던", "스스로", "성찰", "과정", "이유", "알게",
        ]
        REFLECTION_TIMELINE_KW = ["깨달음", "해결", "다음에는"]

        st.markdown("##### 성찰 관련 표현 사용 추이")
        st.caption(
            "주차별 실습일지 본문에 나타난 성찰 관련 키워드(깨달음, 해결, 다음에는)의 사용 횟수입니다. "
            "텍스트에서 집계한 빈도이며, 성찰 역량 평가 결과가 아닙니다."
        )
        if all_logs_flat:
            week_counts: dict[str, dict[str, int]] = defaultdict(
                lambda: {k: 0 for k in REFLECTION_TIMELINE_KW}
            )
            for row in all_logs_flat:
                bsr = get_reflection_body(row.get("bsr") or "").strip()
                d_str = row.get("date", "")
                if not d_str:
                    continue
                try:
                    dt = datetime.datetime.strptime(d_str, "%Y-%m-%d")
                    wk = f"{dt.year}-W{dt.isocalendar()[1]:02d}"
                except (ValueError, TypeError):
                    wk = d_str[:7] if len(d_str) >= 7 else d_str
                for kw in REFLECTION_TIMELINE_KW:
                    if kw in bsr:
                        week_counts[wk][kw] += 1
            if week_counts:
                weeks_sorted = sorted(week_counts.keys())
                tl_data = [{"주차": w, **week_counts[w]} for w in weeks_sorted]
                df_tl = pd.DataFrame(tl_data)
                fig_tl = go.Figure()
                for kw in REFLECTION_TIMELINE_KW:
                    fig_tl.add_trace(
                        go.Scatter(
                            x=df_tl["주차"], y=df_tl[kw],
                            name=kw, mode="lines+markers", line=dict(width=2),
                        )
                    )
                fig_tl.update_layout(
                    height=280, margin=dict(l=50, r=30, t=30, b=80),
                    xaxis_tickangle=-45,
                    legend=dict(orientation="h", yanchor="bottom", y=1.02),
                    paper_bgcolor="rgba(255,255,255,0)",
                    plot_bgcolor="rgba(255,255,255,0)",
                )
                st.plotly_chart(fig_tl, width="stretch")
            else:
                st.info("주차별 데이터가 조회되지 않았습니다.", icon=":material/info:")
        else:
            st.info("분석 대상 실습일지가 조회되지 않았습니다.", icon=":material/info:")

        st.markdown("##### 성찰 관련 키워드 사용 빈도")
        st.caption(
            "전체 일지 본문에서 성찰 관련 키워드가 나타난 횟수를 날짜별로 집계한 값입니다."
        )
        if all_logs_flat:
            date_counts: dict[str, dict[str, int]] = defaultdict(
                lambda: {k: 0 for k in REFLECTION_KEYWORDS}
            )
            for row in all_logs_flat:
                bsr = get_reflection_body(row.get("bsr") or "").strip()
                d = row.get("date", "")
                if not d:
                    continue
                for kw in REFLECTION_KEYWORDS:
                    if kw in bsr:
                        date_counts[d][kw] += 1
            dates_sorted = sorted(date_counts.keys())
            if dates_sorted:
                chart_data = []
                for d in dates_sorted:
                    row_data = {"날짜": d}
                    for kw in REFLECTION_KEYWORDS:
                        row_data[kw] = date_counts[d][kw]
                    chart_data.append(row_data)
                df_kw = pd.DataFrame(chart_data)
                fig_kw = px.bar(
                    df_kw,
                    x="날짜",
                    y=REFLECTION_KEYWORDS,
                    barmode="stack",
                    color_discrete_sequence=[
                        P.get("primary", "#0f766e"), P.get("accent", "#14b8a6"),
                        "#64748b", "#94a3b8", "#cbd5e1", "#e2e8f0",
                        "#475569", "#334155", "#1e293b", "#0f172a",
                        "#f1f5f9", "#f8fafc",
                    ][:12],
                    category_orders={"날짜": dates_sorted},
                )
                fig_kw.update_layout(
                    margin=dict(l=50, r=30, t=40, b=100),
                    xaxis_tickangle=-45,
                    height=360,
                    paper_bgcolor="rgba(255,255,255,0)",
                    plot_bgcolor="rgba(255,255,255,0)",
                    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                )
                st.plotly_chart(fig_kw, width="stretch")
            else:
                st.info("날짜별 데이터가 조회되지 않았습니다.", icon=":material/info:")
        else:
            st.info("분석 대상 실습일지가 조회되지 않았습니다.", icon=":material/info:")


# ═══════════════════════════════════════════════════════════════════
# 메뉴 3. 학생별 일지와 NCS 기록
# ═══════════════════════════════════════════════════════════════════
def _render_job_area_experience_radar(logs: list[dict]) -> None:
    """직무 영역별 실무 경험 분포 — 키워드 상대 비율(공식 성취도 점수 아님)."""
    st.markdown("**직무 영역별 실무 경험 분포**")
    text_all = " ".join(get_reflection_body(str(r.get("bsr", ""))) for r in logs)
    axes = ["설계", "제작", "계측", "제어", "안전"]
    keywords = {
        "설계": ["설계", "회로도", "스키매틱", "시뮬레이션"],
        "제작": ["조립", "납땜", "배선", "배관", "장착"],
        "계측": ["측정", "멀티미터", "오실로스코프", "메거", "계측"],
        "제어": ["PLC", "인버터", "시퀀스", "프로그램", "모터제어"],
        "안전": ["안전", "접지", "감전", "보호구", "LOTO", "인터록"],
    }
    scores = [sum(text_all.count(k) for k in keywords[a]) for a in axes]
    total = float(sum(scores))
    if total <= 0:
        values = [0.0] * len(axes)
    else:
        values = [s / total * 100.0 for s in scores]
    r_vals = list(values) + [values[0]]
    theta_vals = axes + [axes[0]]

    _teal = "15, 118, 110"
    fig = go.Figure()
    for ring in [25, 50, 75]:
        fig.add_trace(
            go.Scatterpolar(
                r=[ring] * (len(axes) + 1),
                theta=theta_vals,
                fill="toself",
                fillcolor=f"rgba({_teal}, 0.04)",
                line=dict(color=f"rgba({_teal}, 0.2)", width=1, dash="dot"),
                name="",
                showlegend=False,
            )
        )
    fig.add_trace(
        go.Scatterpolar(
            r=r_vals,
            theta=theta_vals,
            fill="toself",
            line=dict(color=P["primary"], width=2),
            fillcolor=f"rgba({_teal}, 0.15)",
            showlegend=False,
        )
    )
    fig.update_layout(
        polar=dict(
            radialaxis=dict(
                visible=True,
                range=[0, 100],
                tickvals=[0, 25, 50, 75, 100],
                ticksuffix="%",
                tickfont=dict(size=13, color="#64748b"),
                gridcolor=f"rgba({_teal}, 0.12)",
                linecolor=f"rgba({_teal}, 0.15)",
            ),
            angularaxis=dict(
                tickfont=dict(size=15, color=P["text"]),
                gridcolor=f"rgba({_teal}, 0.12)",
            ),
            bgcolor="rgba(248, 250, 252, 0.6)",
        ),
        paper_bgcolor="rgba(255,255,255,0)",
        plot_bgcolor="rgba(255,255,255,0)",
        margin=dict(l=72, r=72, t=36, b=56),
        showlegend=False,
        height=420,
    )
    st.plotly_chart(fig, width="stretch")
    st.markdown(
        '<p style="margin:0.45rem 0 0.2rem 0;padding:0 0.1rem 0.25rem 0.1rem;'
        'font-size:0.86rem;line-height:1.55;color:#64748b;word-break:keep-all;">'
        "※ 누적된 실습기록을 기준으로 한 경험 분포이며, "
        "공식 NCS 성취도 평가 결과가 아닙니다.</p>",
        unsafe_allow_html=True,
    )


def _render_portfolio_review_view(students: list[dict]) -> None:
    """좌측 사이드바 「학생별 일지와 NCS 기록」 본문.

    저장된 실습일지와 NCS 연계 기록을 조회한다.
    progress_json 진도율·달성률은 표시에 사용하지 않는다.
    """
    if not students:
        st.info("등록된 학생이 존재하지 않습니다.", icon=":material/info:")
        return

    # ─── 학생 선택 ───
    with st.container(border=True):
        selected_uid = st.selectbox(
            "조회할 학생",
            options=[s["uid"] for s in students],
            format_func=student_label,
            key="portfolio_review_student",
        )

    logs = list_logs(selected_uid)
    seed_progress_if_missing(selected_uid, DEFAULT_NCS_PROGRESS)
    profile = get_student_profile(selected_uid)
    unit_counts: dict[str, int] = {u: 0 for u in DEFAULT_NCS_PROGRESS}
    for r in logs:
        u = _resolve_ncs_unit(r.get("ncs_unit") or "")
        if u and u != "결석처리":
            unit_counts[u] = unit_counts.get(u, 0) + 1
    linked_ncs = sum(1 for n in unit_counts.values() if n > 0)

    # ─── 포트폴리오 헤더 + KPI ───
    with st.container(border=True):
        st.markdown(
            f"""
            <div style='padding:0.5rem 0 0.75rem 0;'>
              <p style='margin:0 0 0.2rem 0;font-size:0.75rem;color:{P["text_muted"]};
                letter-spacing:0.04em;'>NCS 국가직무능력표준 기반</p>
              <h3 style='margin:0;color:{P["primary"]};font-size:1.25rem;'>
                {student_label(selected_uid)} · NCS 기반 실무 경험 현황
              </h3>
              <p style='margin:0.25rem 0 0 0;font-size:0.88rem;color:{P["text_secondary"]};'>
                용산철도고등학교 산학일체형 도제학교 · 교사 검토 화면
              </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        hm1, hm2, hm3 = st.columns(3)
        hm1.metric("누적 실습", f"{len(logs)}건")
        hm2.metric("연계 NCS 능력단위", f"{linked_ncs}개")
        hm3.metric("기술 스택", f"{len(profile.get('tech_stack') or [])}개")

    # ─── 직무 영역 분포 + NCS 능력단위별 기록 건수 ───
    with st.container(border=True):
        st.subheader("NCS 기반 실무 경험 현황", divider="gray")
        if logs:
            col_radar, col_table = st.columns(2)
            with col_radar:
                _render_job_area_experience_radar(logs)
            with col_table:
                st.markdown("**NCS 능력단위별 실무 경험 축적 현황**")
                count_rows = [
                    {"능력단위": format_ncs_unit(u), "기록 건수": n}
                    for u, n in sorted(
                        unit_counts.items(),
                        key=lambda x: (-x[1], format_ncs_unit(x[0])),
                    )
                ]
                count_df = pd.DataFrame(count_rows)

                def _mute_zero(row: pd.Series) -> list[str]:
                    if int(row.get("기록 건수") or 0) == 0:
                        return ["color: #94a3b8"] * len(row)
                    return [""] * len(row)

                st.dataframe(
                    count_df.style.apply(_mute_zero, axis=1),
                    width="stretch",
                    hide_index=True,
                    height=420,
                )
                st.caption("저장된 실습일지의 ncs_unit별 기록 건수입니다. 0건 단위는 연하게 표시합니다.")
        else:
            st.info(
                "저장된 일지가 없어 실무 경험 현황을 표시할 수 없습니다.",
                icon=":material/info:",
            )

    # ─── 실습 일지 목록 (체크박스 일괄 삭제) ───
    with st.container(border=True):
        st.subheader("실습일지 목록", divider="gray")
        st.caption(
            "해당 학생의 실습 일지를 날짜순으로 조회합니다. "
            "삭제가 필요하면 체크 후 [선택된 일지 삭제]를 사용하세요."
        )
        if not logs:
            st.info("작성된 실습일지가 조회되지 않았습니다.", icon=":material/info:")
        else:
            sorted_portfolio_logs = sorted(logs, key=_log_sort_key_asc)
            _render_teacher_journal_list_bulk_delete(selected_uid, sorted_portfolio_logs)


# ═══════════════════════════════════════════════════════════════════
# 메뉴: 생활기록부(세특) 작성
# ═══════════════════════════════════════════════════════════════════
def _render_seuteuk_record_view(students: list[dict]) -> None:
    """학생 실습 일지(logs)를 바탕으로 세특 초안을 AI 생성·편집·저장한다."""
    if not students:
        st.info("등록된 학생이 존재하지 않습니다.", icon=":material/info:")
        return

    st.caption(
        "학생이 작성한 실습 일지를 종합 분석해 **세부능력 및 특기사항(세특)** 초안을 생성합니다. "
        "저장 시 `school_records` 시트에 기록되며, `logs`·`students` 데이터는 변경하지 않습니다. "
        "AI 결과는 공식 학생부에 자동 반영되지 않으며, 교사 검토 후 수정·활용하세요."
    )

    selected_uid = st.selectbox(
        "학생 선택",
        options=[s["uid"] for s in students],
        format_func=student_label,
        key="seuteuk_record_student",
    )

    logs = list_logs(selected_uid)
    _corpus_preview, summary_meta = summarize_logs_for_school_record(logs)

    with st.container(border=True):
        st.markdown(f"**{student_label(selected_uid)}** · 누적 실습 **{len(logs)}건**")
        if summary_meta.get("unit_stats"):
            top_line = " · ".join(
                f"{s['unit']} {s['count']}건"
                for s in summary_meta["unit_stats"][:4]
            )
            st.caption(f"주요 NCS 능력단위: {top_line}")
            if summary_meta.get("top_unit"):
                st.caption(
                    f"AI 초안에는 가장 많이 수행한 **[{summary_meta['top_unit']}]** 가 "
                    "대괄호 형태로 포함됩니다."
                )
        if len(logs) > summary_meta.get("sampled_logs", len(logs)):
            st.caption(
                f"AI 분석 시 전체 {len(logs)}건 중 대표 {summary_meta.get('sampled_logs', 0)}건을 "
                "요약·샘플링해 토큰 한도를 넘지 않도록 처리합니다."
            )

    input_key = f"seuteuk_record_input_{selected_uid}"
    loaded_key = f"_seuteuk_record_loaded_{selected_uid}"
    if not st.session_state.get(loaded_key):
        existing = get_school_record(selected_uid)
        st.session_state[input_key] = (
            (existing.get("record_content") or "") if existing else ""
        )
        st.session_state[loaded_key] = True

    st.caption(
        "※ AI가 생성한 내용은 교사 검토를 위한 초안입니다. "
        "학생의 실제 수행 기록과 사실관계를 확인한 후 수정·활용하세요."
    )

    if st.button(
        "AI 세특 초안 생성",
        key=f"btn_seuteuk_ai_{selected_uid}",
        type="primary",
        width="stretch",
        icon=":material/auto_awesome:",
    ):
        if not logs:
            st.warning("저장된 실습 일지가 없어 초안을 생성할 수 없습니다.", icon=":material/warning:")
        else:
            with st.spinner("실습 일지를 분석하고 세특 초안을 작성하는 중입니다…"):
                draft = _make_seuteuk(selected_uid, logs)
            st.session_state[input_key] = draft
            st.success("AI 세특 초안이 생성되었습니다. 아래에서 수정 후 [최종 저장]을 눌러 주세요.")

    st.text_area(
        "세특(세부능력 및 특기사항) 문구",
        height=280,
        key=input_key,
        placeholder=(
            "예) ○○ 학생은 [전자부품장착] 영역을 중심으로 NCS 기반 실습에서 …"
        ),
    )

    saved = get_school_record(selected_uid)
    if saved and saved.get("updated_at"):
        st.caption(f"마지막 저장: {saved.get('updated_at')}")

    if st.button(
        "최종 저장",
        key=f"btn_seuteuk_save_{selected_uid}",
        width="stretch",
        icon=":material/save:",
    ):
        body = (st.session_state.get(input_key) or "").strip()
        if not body:
            st.warning("저장할 세특 문구를 입력해 주세요.", icon=":material/warning:")
        else:
            save_school_record(selected_uid, body)
            st.success(
                f"{student_label(selected_uid)} 학생의 세특 문구가 저장되었습니다.",
                icon=":material/check_circle:",
            )


# ═══════════════════════════════════════════════════════════════════
# 메뉴: 지도교사 종합의견 관리
# ═══════════════════════════════════════════════════════════════════
def _render_teacher_comment_view(students: list[dict]) -> None:
    """지도교사 종합의견 작성·임시 저장·확정 저장(학생 공개)."""
    if not students:
        st.info("등록된 학생이 존재하지 않습니다.", icon=":material/info:")
        return

    st.caption(
        "학생 포트폴리오에 반영될 **지도교사 종합의견**을 작성합니다. "
        "[확정 저장]된 의견만 학생 화면·포트폴리오 HTML/PDF에 노출됩니다."
    )

    selected_uid = st.selectbox(
        "학생 선택",
        options=[s["uid"] for s in students],
        format_func=student_label,
        key="teacher_comment_student",
    )

    logs = list_logs(selected_uid)

    with st.container(border=True):
        st.subheader("지도교사 종합의견", divider="gray")
        st.caption(
            "본문은 학생 포트폴리오의 [지도교사 종합의견] 영역에 반영됩니다. "
            "[확정 저장]으로 저장된 의견만 학생 화면에 노출됩니다."
        )

        teacher_input_key = f"teacher_comment_input_{selected_uid}"
        loaded_marker_key = f"_teacher_loaded_for_{selected_uid}"
        if not st.session_state.get(loaded_marker_key):
            existing = get_portfolio_comment(selected_uid)
            st.session_state[teacher_input_key] = (
                (existing.get("comment_text") or "") if existing else ""
            )
            st.session_state[loaded_marker_key] = True

        st.caption(
            "※ AI가 생성한 문안은 학생의 누적 실습기록을 바탕으로 작성한 "
            "교사 검토용 초안입니다. 사실관계를 확인하고 수정한 후 확정해주세요."
        )

        if st.button(
            "✨ AI 종합의견 초안 자동 생성",
            key=f"btn_teacher_comment_ai_{selected_uid}",
            type="primary",
            width="stretch",
            icon=":material/auto_awesome:",
        ):
            if not logs:
                st.warning(
                    "저장된 실습 일지가 없어 종합의견 초안을 생성할 수 없습니다.",
                    icon=":material/warning:",
                )
            else:
                with st.spinner("실습 일지를 분석하고 종합의견 초안을 작성하는 중입니다…"):
                    draft = generate_teacher_comprehensive_comment_draft(
                        logs,
                        student_label(selected_uid),
                        api_key=resolve_google_api_key(),
                    )
                st.session_state[teacher_input_key] = draft
                st.success(
                    "AI 종합의견 초안이 생성되었습니다. 아래에서 수정 후 저장해 주세요.",
                    icon=":material/check_circle:",
                )

        st.text_area(
            "교사 코멘트",
            height=320,
            key=teacher_input_key,
            placeholder=(
                "예) ○○ 학생은 한 학기 동안 실습에 성실히 참여하였으며, "
                "어려운 상황에서도 끈기 있게 문제 원인을 찾으려는 태도가 인상적이었다. "
                "안전 수칙을 스스로 점검하고, 동료와 협력하는 모습에서 성장이 보였다…"
            ),
        )

        existing_row = get_portfolio_comment(selected_uid)
        if existing_row:
            last_at = existing_row.get("updated_at", "")
            confirmed = int(existing_row.get("is_confirmed") or 0)
            status_label = "확정 저장됨 (학생 노출)" if confirmed else "임시 저장 상태"
            st.caption(f"최근 갱신: {last_at} · 상태: {status_label}")

        btn_a, btn_b = st.columns([1, 1])
        with btn_a:
            if st.button(
                "임시 저장",
                key=f"btn_save_draft_{selected_uid}",
                width="stretch",
                icon=":material/save:",
            ):
                body = (st.session_state.get(teacher_input_key) or "").strip()
                if not body:
                    st.warning("저장할 내용을 입력해 주십시오.", icon=":material/warning:")
                else:
                    save_portfolio_comment(selected_uid, body, "", confirmed=False)
                    st.success(
                        "임시 저장이 완료되었습니다. 학생 화면에는 아직 표시되지 않습니다.",
                        icon=":material/check_circle:",
                    )
        with btn_b:
            if st.button(
                "확정 저장 (학생 공개)",
                key=f"btn_save_final_{selected_uid}",
                width="stretch",
                type="primary",
                icon=":material/check_circle:",
            ):
                body = (st.session_state.get(teacher_input_key) or "").strip()
                if not body:
                    st.warning("저장할 내용을 입력해 주십시오.", icon=":material/warning:")
                else:
                    level, _cmt = _evaluate_seungwa_reflection(logs)
                    save_portfolio_comment(selected_uid, body, level, confirmed=True)
                    st.success(
                        "학생 포트폴리오에 지도교사 의견이 확정 반영되었습니다.",
                        icon=":material/check_circle:",
                    )


# ═══════════════════════════════════════════════════════════════════
# 메뉴: 학생별 직무 포트폴리오 (학생 화면과 동일한 HTML/PDF 출력)
# ═══════════════════════════════════════════════════════════════════
def _render_student_job_portfolio_view(students: list[dict]) -> None:
    if not students:
        st.info("등록된 학생이 존재하지 않습니다.", icon=":material/info:")
        return

    selected_uid = st.selectbox(
        "조회할 학생",
        options=[s["uid"] for s in students],
        format_func=student_label,
        key="job_portfolio_student",
    )

    logs = list_logs(selected_uid)
    prog = seed_progress_if_missing(selected_uid, DEFAULT_NCS_PROGRESS)

    # ── 포트폴리오 수록 실습 선택(UI는 교사 화면 세션 기준) ──
    with st.container(border=True):
        st.subheader("포트폴리오 수록 실습 선택", divider="gray")
        st.caption("체크된 항목만 포트폴리오(HTML/PDF)에 포함됩니다.")

        month_groups: dict[str, list[dict]] = {}
        for row in logs:
            date_str = log_display_date(row)
            d = parse_calendar_date(date_str)
            if d is None:
                key = "0000-00"
                label = "날짜 미상"
                sort_date = datetime.date.min
            else:
                key = f"{d.year:04d}-{d.month:02d}"
                label = f"{d.year}년 {d.month}월"
                sort_date = d
            bucket = month_groups.setdefault(key, [])
            bucket.append({"_row": row, "_sort_date": sort_date, "_label": label})

        sorted_month_keys = sorted(month_groups.keys(), reverse=True)
        log_ids = _collect_teacher_pf_log_ids(logs)
        _sync_teacher_pf_checkbox_states(selected_uid, log_ids)

        select_all_label = (
            "☐ 전체 일지 해제"
            if st.session_state.teacher_pf_select_all
            else "☑️ 전체 일지 선택 / 해제"
        )
        st.button(
            select_all_label,
            key=f"teacher_pf_select_all_btn_{selected_uid}",
            disabled=not log_ids,
            on_click=_on_toggle_teacher_pf_select_all,
            args=(selected_uid, log_ids),
        )

        selected_ids: list[int] = []
        for idx, mkey in enumerate(sorted_month_keys):
            entries = sorted(month_groups[mkey], key=lambda e: e["_sort_date"], reverse=True)
            month_label = entries[0]["_label"] if entries else mkey
            is_first = idx == 0
            with st.expander(
                f"{month_label} 실습 기록 ({len(entries)}건)",
                expanded=is_first,
            ):
                for e in entries:
                    row = e["_row"]
                    try:
                        lid = int(row.get("id") or 0)
                    except (TypeError, ValueError):
                        lid = 0
                    d_sort = e["_sort_date"]
                    if d_sort == datetime.date.min:
                        date_short = (row.get("date") or "—")
                    else:
                        date_short = f"{d_sort.month:02d}.{d_sort.day:02d}"
                    ncs_name = _resolve_ncs_unit(row.get("ncs_unit", "") or "")
                    snippet = _bsr_preview_snippet(row.get("bsr") or "", max_len=30)
                    if ncs_name and snippet:
                        label = f"[{date_short}] {format_ncs_unit(ncs_name)} | {snippet}"
                    elif ncs_name:
                        label = f"[{date_short}] {format_ncs_unit(ncs_name)}"
                    elif snippet:
                        label = f"[{date_short}] {snippet}"
                    else:
                        label = f"[{date_short}]"
                    cb_key = _teacher_pf_sel_key(selected_uid, lid)
                    dict_key = _teacher_pf_log_checkboxes_dict_key(selected_uid, lid)
                    if dict_key in st.session_state.teacher_pf_log_checkboxes:
                        st.session_state[cb_key] = st.session_state.teacher_pf_log_checkboxes[dict_key]
                    checked = st.checkbox(label, key=cb_key)
                    st.session_state.teacher_pf_log_checkboxes[dict_key] = checked
                    if checked:
                        selected_ids.append(lid)

        if log_ids:
            st.session_state.teacher_pf_select_all = all(
                st.session_state.teacher_pf_log_checkboxes.get(
                    _teacher_pf_log_checkboxes_dict_key(selected_uid, x), False
                )
                for x in log_ids
            )

        selected_logs = [r for r in logs if int(r.get("id") or 0) in selected_ids]

    # ── HTML 생성/다운로드/미리보기 (student_view 로직 재사용) ──
    resume_html = _build_resume_page_html(selected_uid, get_student_profile(selected_uid), prog, logs)
    projects_html = _build_project_pages_html(selected_logs)
    portfolio_css = _portfolio_css()
    inner_html = (
        "<div class='portfolio-print-wrapper'><div class='portfolio-doc'>"
        f"{resume_html}"
        f"{projects_html}"
        "</div></div>"
    )
    full_html = (
        "<!DOCTYPE html><html lang='ko'><head><meta charset='utf-8'/>"
        "<meta name='viewport' content='width=device-width,initial-scale=1'/>"
        "<title>NCS 직무 포트폴리오</title>"
        "<link rel='preconnect' href='https://fonts.googleapis.com'>"
        "<link rel='preconnect' href='https://fonts.gstatic.com' crossorigin>"
        "<link href='https://fonts.googleapis.com/css2?"
        "family=Noto+Sans+KR:wght@400;500;600;700;800&display=swap' rel='stylesheet'>"
        f"<style>{portfolio_css}</style>"
        "</head><body>"
        + inner_html
        + "</body></html>"
    )

    with st.container(border=True):
        st.subheader("포트폴리오 내보내기 및 미리보기", divider="gray")
        st.download_button(
            label="포트폴리오 HTML 다운로드 (브라우저에서 Ctrl+P → PDF 저장)",
            data=full_html.encode("utf-8"),
            file_name=f"{selected_uid}_portfolio.html",
            mime="text/html",
            key=f"t_portfolio_html_dl_{selected_uid}",
            type="primary",
            width="stretch",
            icon=":material/download:",
        )
        st.caption(
            "다운로드한 HTML 파일을 브라우저에서 열고 Ctrl+P 인쇄 대화상자의 [PDF로 저장]을 선택하시기 바랍니다."
        )
        st.markdown("##### 미리보기")
        render_portfolio_print_button(key=f"t_portfolio_print_{selected_uid}")
        _preview_html = f"<style>{portfolio_css}</style>{inner_html}"
        if hasattr(st, "html"):
            st.html(_preview_html)
        else:
            import streamlit.components.v1 as components

            components.html(_preview_html, height=1800, scrolling=True)


# ═══════════════════════════════════════════════════════════════════
# 계정 관리: 학생 ID 조회 + 개별 비밀번호 재설정 (기존 비밀번호는 표시하지 않음)
# ═══════════════════════════════════════════════════════════════════
def _render_account_management_view() -> None:
    with st.container(border=True):
        st.subheader("계정 관리", divider="gray")
        st.caption(
            "학생 계정의 아이디를 확인하고, 분실 시에만 새 비밀번호로 재설정할 수 있습니다. "
            "기존 비밀번호는 조회할 수 없으며 화면에 표시하지 않습니다."
        )

        creds = list_user_credentials()
        students_creds = sorted(
            [c for c in creds if c.get("role") == "student"],
            key=lambda c: _student_sort_key(c["uid"]),
        )
        teacher_creds = [c for c in creds if c.get("role") == "teacher"]

        reset_ok = st.session_state.pop("_pw_reset_ok", None)
        if reset_ok:
            st.success(
                f"{reset_ok} 학생의 비밀번호가 재설정되었습니다. "
                "새 비밀번호는 화면에 표시되지 않습니다.",
                icon=":material/check_circle:",
            )

        # ─── 학생 계정 목록 ───
        st.markdown("##### 학생 계정 목록")
        if not students_creds:
            st.info("등록된 학생이 존재하지 않습니다.", icon=":material/info:")
        else:
            rows = [
                {
                    "번호": _student_sort_key(c["uid"]),
                    "이름": student_label(c["uid"]),
                    "아이디": c["uid"],
                }
                for c in students_creds
            ]
            df = pd.DataFrame(rows).sort_values(by="번호").reset_index(drop=True)
            st.dataframe(
                df,
                width="stretch",
                hide_index=True,
                column_config={
                    "번호": st.column_config.NumberColumn(width="small"),
                    "이름": st.column_config.TextColumn(width="small"),
                    "아이디": st.column_config.TextColumn(width="medium"),
                },
            )

        # ─── 교사 계정 (참고용) ───
        if teacher_creds:
            st.markdown("##### 교사 계정 (참고)")
            t_df = pd.DataFrame(
                [
                    {
                        "역할": "교사",
                        "아이디": c["uid"],
                    }
                    for c in teacher_creds
                ]
            )
            st.dataframe(t_df, width="stretch", hide_index=True)

        st.divider()

        # ─── 학생 비밀번호 재설정 ───
        st.markdown("##### 학생 비밀번호 재설정")
        st.caption(
            "학생이 비밀번호를 분실하거나 변경을 요청한 경우, 새 비밀번호를 입력해 재설정합니다. "
            "기존 비밀번호는 확인할 수 없습니다. "
            "재설정 후에는 학생이 본인 사이드바에서 새로운 비밀번호로 다시 변경할 수 있습니다."
        )
        if students_creds:
            col_pick, col_pw, col_btn = st.columns([1.2, 1.2, 1])
            with col_pick:
                target_uid = st.selectbox(
                    "대상 학생",
                    options=[c["uid"] for c in students_creds],
                    format_func=student_label,
                    key="account_reset_target",
                )
            with col_pw:
                new_pw = st.text_input(
                    "새 비밀번호",
                    type="password",
                    key="account_reset_new_pw",
                    help="비워 두면 기본값 1234로 초기화됩니다.",
                )
            with col_btn:
                st.markdown("<div style='height:1.6rem'></div>", unsafe_allow_html=True)
                if st.button(
                    "비밀번호 재설정",
                    width="stretch",
                    type="primary",
                    icon=":material/lock_reset:",
                ):
                    pw_to_set = (new_pw or "").strip() or "1234"
                    if len(pw_to_set) < 4:
                        st.error(
                            "비밀번호는 4자 이상이어야 합니다.",
                            icon=":material/error:",
                        )
                    elif update_password(target_uid, pw_to_set):
                        st.session_state.pop("account_reset_new_pw", None)
                        st.session_state["_pw_reset_ok"] = student_label(target_uid)
                        st.rerun()
                    else:
                        st.error(
                            "비밀번호 재설정에 실패하였습니다.",
                            icon=":material/error:",
                        )


def _teacher_merged_logs_backup_csv(snapshot: dict[str, list[dict[str, Any]]]) -> bytes:
    """여러 학생 일지 스냅샷을 하나의 CSV로 합친다."""
    acc: list[dict[str, Any]] = []
    for suid, rows in snapshot.items():
        for r in rows:
            d = dict(r)
            d["student_uid"] = suid
            acc.append(d)
    if not acc:
        return logs_to_csv_bytes([], owner_uid="")
    return pd.DataFrame(acc).to_csv(index=False).encode("utf-8-sig")


@st.dialog("실습 일지 삭제 확인 (교사)")
def _dlg_teacher_delete_one_log(student_uid: str, row: dict[str, Any]) -> None:
    lid = row.get("id")
    st.markdown(f"**삭제하시겠습니까?**  \n학생 **{student_uid}** · 일지 **#{lid}** · **{row.get('date', '—')}**")
    st.caption("복구할 수 없습니다. 백업 CSV를 받은 뒤 진행하세요.")
    st.download_button(
        "삭제 대상 일지 백업 (CSV)",
        data=logs_to_csv_bytes([row], owner_uid=student_uid),
        file_name=f"backup_log_{student_uid}_{lid}.csv",
        mime="text/csv",
        key=f"tch_dlg_dl_one_{student_uid}_{lid}",
    )
    c1, c2 = st.columns(2)
    with c1:
        if st.button("취소", key=f"tch_dlg_can_one_{student_uid}_{lid}", width="stretch"):
            st.session_state.pop("_tch_dlg_journal_one", None)
            st.rerun()
    with c2:
        if st.button("예, 삭제합니다", type="primary", key=f"tch_dlg_go_one_{student_uid}_{lid}", width="stretch"):
            delete_log(student_uid, int(lid))
            st.session_state.pop("_tch_dlg_journal_one", None)
            st.rerun()


@st.dialog("학생 일지 전체 삭제 확인 (교사)")
def _dlg_teacher_clear_student_logs(student_uid: str, rows: list[dict[str, Any]]) -> None:
    n = len(rows)
    st.markdown(f"**정말 이 학생의 일지를 모두 삭제하시겠습니까?**  \n대상: **{student_uid}** · **{n}건**")
    st.caption("복구할 수 없습니다. NCS 진행률도 초기화됩니다. 백업 CSV를 저장하세요.")
    st.download_button(
        "해당 학생 일지 전체 백업 (CSV)",
        data=logs_to_csv_bytes(rows, owner_uid=student_uid),
        file_name=f"backup_all_logs_{student_uid}.csv",
        mime="text/csv",
        key=f"tch_dlg_dl_clr_stu_{student_uid}",
    )
    c1, c2 = st.columns(2)
    with c1:
        if st.button("취소", key=f"tch_dlg_can_clr_stu_{student_uid}", width="stretch"):
            st.session_state.pop("_tch_dlg_clear_one", None)
            st.rerun()
    with c2:
        if st.button("예, 모두 삭제합니다", type="primary", key=f"tch_dlg_go_clr_stu_{student_uid}", width="stretch"):
            clear_logs(student_uid)
            st.session_state.pop("_tch_dlg_clear_one", None)
            st.rerun()


@st.dialog("전체 학생 일지 삭제 확인 (교사)")
def _dlg_teacher_clear_all_logs(snapshot: dict[str, list[dict[str, Any]]]) -> None:
    total = sum(len(v) for v in snapshot.values())
    st.markdown(f"**정말 전체 학생의 일지를 삭제하시겠습니까?**  \n총 **{total}건** (학생 수 {len(snapshot)}명)")
    st.caption("복구할 수 없습니다. 각 학생의 NCS 진행률도 초기화됩니다.")
    st.download_button(
        "전체 학생 일지 백업 (CSV)",
        data=_teacher_merged_logs_backup_csv(snapshot),
        file_name="backup_all_students_logs.csv",
        mime="text/csv",
        key="tch_dlg_dl_clr_all",
    )
    c1, c2 = st.columns(2)
    with c1:
        if st.button("취소", key="tch_dlg_can_clr_all", width="stretch"):
            st.session_state.pop("_tch_dlg_clear_all", None)
            st.rerun()
    with c2:
        if st.button("예, 전체 삭제합니다", type="primary", key="tch_dlg_go_clr_all", width="stretch"):
            for suid in snapshot:
                clear_logs(suid)
            st.session_state.pop("_tch_dlg_clear_all", None)
            st.rerun()


@st.dialog("학생 이력서 삭제 확인 (교사)")
def _dlg_teacher_clear_profile(student_uid: str) -> None:
    prof = get_student_profile(student_uid)
    st.markdown(f"**이 학생의 저장된 이력서·표지 정보를 모두 삭제하시겠습니까?**  \n대상: **{student_uid}**")
    st.caption("실습 일지는 삭제되지 않습니다. 복구할 수 없습니다.")
    st.download_button(
        "현재 이력서 백업 (JSON)",
        data=profile_to_json_bytes(prof),
        file_name=f"backup_profile_{student_uid}.json",
        mime="application/json",
        key=f"tch_dlg_dl_prof_{student_uid}",
    )
    c1, c2 = st.columns(2)
    with c1:
        if st.button("취소", key=f"tch_dlg_can_prof_{student_uid}", width="stretch"):
            st.session_state.pop("_tch_dlg_profile", None)
            st.rerun()
    with c2:
        if st.button("예, 이력서를 삭제합니다", type="primary", key=f"tch_dlg_go_prof_{student_uid}", width="stretch"):
            clear_student_profile(student_uid)
            st.session_state.pop("_tch_dlg_profile", None)
            st.rerun()


def _run_teacher_delete_dialogs() -> None:
    p0 = st.session_state.get("_tch_dlg_journal_one")
    if isinstance(p0, dict) and p0.get("sel_uid") and p0.get("row"):
        _dlg_teacher_delete_one_log(str(p0["sel_uid"]), p0["row"])
    p1 = st.session_state.get("_tch_dlg_clear_one")
    if isinstance(p1, dict) and p1.get("uid") and isinstance(p1.get("rows"), list):
        _dlg_teacher_clear_student_logs(str(p1["uid"]), p1["rows"])
    p2 = st.session_state.get("_tch_dlg_clear_all")
    if isinstance(p2, dict):
        _dlg_teacher_clear_all_logs(p2)
    p3 = st.session_state.get("_tch_dlg_profile")
    if isinstance(p3, str) and p3:
        _dlg_teacher_clear_profile(p3)


# ═══════════════════════════════════════════════════════════════════
# 진입점: 좌측 사이드바 라디오 + 우측 메인 분할 레이아웃
# ═══════════════════════════════════════════════════════════════════
def show_teacher() -> None:
    students = sorted(
        [u for u in list_users() if u["uid"] != TEACHER_UID],
        key=lambda u: _student_sort_key(u["uid"]),
    )
    NAV_OPTIONS = [
        "학급 대시보드",
        "실습 일지 정밀 점검",
        "학생별 일지와 NCS 기록",
        "학생별 직무 포트폴리오",
        "생활기록부(세특) 작성",
        "지도교사 종합의견 관리",
        "계정 관리",
    ]

    # 학생 화면과 같은 내비게이션 스타일을 쓰되 라우팅 값은 기존 이름을 유지한다.
    short = dict(zip(NAV_OPTIONS, [
        "학급 홈", "일지 점검", "학생 기록", "포트폴리오", "세특 작성", "종합의견", "계정 관리",
    ]))
    with st.container(key="student_bar"):
        brand, menu, account = st.columns([1.35, 4.5, .65], vertical_alignment="center")
        with brand:
            st.html('<div class="ncsbrand"><i>⌁</i> NCS 직무 포트폴리오</div>')
        with menu:
            nav = st.radio("교사 메뉴", NAV_OPTIONS, horizontal=True, format_func=short.get,
                           key="teacher_nav", label_visibility="collapsed")
        with account:
            with st.popover("교사", width="stretch"):
                st.caption(f"등록 학생 {len(students)}명")
                render_password_change_expander(TEACHER_UID, key_prefix="teacher")
                if st.button("로그아웃", key="teacher_exit", width="stretch"):
                    st.session_state.clear()
                    st.rerun()

    st.html(f'<div class="teacher-heading"><h2>{nav}</h2><span>등록 학생 {len(students)}명</span></div>')
    with st.container(key="teacher_workspace"):
        _render_teacher_page(students, nav, NAV_OPTIONS)


def _render_teacher_page(students, nav, NAV_OPTIONS):
    # ─── 메인 본문 라우팅 ───
    if nav in NAV_OPTIONS[:2]:
        overview = _collect_class_overview(students)
    if nav == NAV_OPTIONS[0]:
        tab1, tab2, tab3 = st.tabs(
            [
                ":material/dashboard: 종합 현황",
                ":material/person_search: 학생별 상세보기",
                ":material/database: 데이터 행정",
            ]
        )
        with tab1:
            _render_tab_overview(students, overview)
        with tab2:
            _render_tab_student_journals(students)
        with tab3:
            _render_tab_data_administration(students)
    elif nav == NAV_OPTIONS[1]:
        insp_tab1, insp_tab2, insp_tab3, insp_tab4 = st.tabs(
            ["활동 요약", "NCS 관련 용어 사용 분석", "NCS 실무 경험 분포", "학생별 실습일지 성찰 상세"]
        )
        with insp_tab1:
            _section_activity_summary(students, overview)
        with insp_tab2:
            _section_ncs_term_growth(students)
        with insp_tab3:
            _section_job_heatmap(students, overview)
            _section_reflection_keywords(overview)
        with insp_tab4:
            _section_bsr_detail(students)
    elif nav == NAV_OPTIONS[2]:
        _render_portfolio_review_view(students)
    elif nav == NAV_OPTIONS[3]:
        _render_student_job_portfolio_view(students)
    elif nav == NAV_OPTIONS[4]:
        _render_seuteuk_record_view(students)
    elif nav == NAV_OPTIONS[5]:
        _render_teacher_comment_view(students)
    else:
        _render_account_management_view()

    _run_teacher_delete_dialogs()

