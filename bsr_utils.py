"""BSR 구조 시각화 공용 유틸. [배경][해결][성과] 구간별 색상 하이라이트 + NCS 전문 용어 강조."""
import hashlib
import io
import json
import logging
import os
import re
import time
from typing import Any

_log = logging.getLogger("ai_final.gemini")

# 레이더 역량 축 (학생·교사 뷰 공통)
RADAR_AXES: list[str] = ["설계", "제작", "계측", "제어", "안전"]

_RADAR_KEYWORDS: dict[str, list[str]] = {
    "설계": ["설계", "회로도", "스키매틱", "시뮬레이션"],
    "제작": ["조립", "납땜", "배선", "배관", "장착"],
    "계측": ["측정", "멀티미터", "오실로스코프", "메거", "계측"],
    "제어": ["PLC", "인버터", "시퀀스", "프로그램", "모터제어"],
    "안전": ["안전", "접지", "감전", "보호구", "LOTO", "인터록"],
}

# 실습 기록 수가 적을 때 한 축이 과도하게 100점이 되지 않도록 max 정규화 분모에 바닥을 둔다.
RADAR_MIN_LOGS_FOR_FULL_SCALE = 5
RADAR_MIN_MAX_DENOMINATOR = 5

# 음성(STT) 기능은 v2에서 제거됨 (사진 + 텍스트 입력으로 대체).
# 과거 호환을 위해 임포트 형태가 필요하면 student_view.py 등에서 정리할 것.


# 논문 시연 재현성: 핵심 AI 호출은 gemini-2.5-flash를 기본으로 고정한다.
# list_models()로 첫 모델을 고르지 않는다. 기본 모델 실패 시에만 아래 순서로 fallback.
GEMINI_PRIMARY_MODEL: str = "gemini-2.5-flash"
GEMINI_MODEL_TRY_ORDER: tuple[str, ...] = (
    GEMINI_PRIMARY_MODEL,
    "gemini-2.5-flash-lite",
    "gemini-2.0-flash",
    "gemini-2.0-flash-lite",
    "gemini-1.5-flash",
)
GEMINI_UNIFIED_MODEL: str = GEMINI_PRIMARY_MODEL
GEMINI_TEXT_MODEL_CANDIDATES: tuple[str, ...] = GEMINI_MODEL_TRY_ORDER
GEMINI_VISION_MODEL_CANDIDATES: tuple[str, ...] = GEMINI_MODEL_TRY_ORDER
LAST_GEMINI_MODEL: str | None = None
LAST_GEMINI_FALLBACK: bool = False
_PRIMARY_SKIP_UNTIL: float = 0.0

GEMINI_EMPTY_RESPONSE_MESSAGE: str = (
    "AI가 응답을 생성하지 못했습니다. 다른 사진이나 메모로 시도해 주세요."
)


def discover_gemini_generate_model_names(genai) -> list[str]:
    """현재 API 키로 ``list_models``에 노출된 ``generateContent`` 지원 모델 id(짧은 이름) 목록."""
    names: list[str] = []
    seen: set[str] = set()
    try:
        for m in genai.list_models():
            methods = getattr(m, "supported_generation_methods", None) or []
            if "generateContent" not in methods:
                continue
            raw = (getattr(m, "name", None) or "").strip()
            if not raw:
                continue
            short = raw.split("/", 1)[-1] if "/" in raw else raw
            low = short.lower()
            if "embed" in low or "bge" in low or "imagen" in low or "aqa" in low:
                continue
            if short not in seen:
                seen.add(short)
                names.append(short)
    except Exception:
        return []

    def _sort_key(s: str) -> tuple[int, int, str]:
        n = s.lower()
        if re.match(r"^gemini-2\.\d+-flash(?!-lite)", n):
            tier, sub = 0, 0
        elif "flash-lite" in n and "gemini-2" in n:
            tier, sub = 0, 1
        elif "gemini-2" in n and "flash" in n:
            tier, sub = 1, 0
        elif "gemini-1.5" in n and "flash" in n:
            tier, sub = 2, 0
        elif "gemini-1.5" in n and "pro" in n:
            tier, sub = 3, 0
        elif "gemini-2" in n:
            tier, sub = 4, 0
        elif "gemini" in n:
            tier, sub = 5, 0
        else:
            tier, sub = 9, 0
        preview = 1 if ("preview" in n or re.search(r"\bexp\b", n)) else 0
        return (tier, sub, preview, n)

    names.sort(key=_sort_key)
    return names


def mark_primary_unavailable(reason: str = "") -> None:
    """기본 모델이 429 등으로 막히면 짧은 시간 동안 fallback을 먼저 쓴다."""
    global _PRIMARY_SKIP_UNTIL
    _PRIMARY_SKIP_UNTIL = time.time() + 90.0
    _log.warning(
        "Gemini primary cooldown 90s: primary=%s reason=%s",
        GEMINI_PRIMARY_MODEL,
        reason or "unavailable",
    )


def _note_gemini_model(name: str, *, reason: str = "") -> None:
    """기본 모델이 아닌 경우에만 fallback 로그를 남긴다. UI에는 노출하지 않는다."""
    global LAST_GEMINI_MODEL, LAST_GEMINI_FALLBACK
    LAST_GEMINI_MODEL = name
    LAST_GEMINI_FALLBACK = name != GEMINI_PRIMARY_MODEL
    if LAST_GEMINI_FALLBACK:
        _log.warning(
            "Gemini fallback model used: primary=%s used=%s reason=%s",
            GEMINI_PRIMARY_MODEL,
            name,
            reason or "primary call failed",
        )
    else:
        _log.debug("Gemini model used: %s", name)


def resolved_gemini_model_candidates(
    genai=None,
    static_tail: tuple[str, ...] | None = None,
) -> list[str]:
    """``gemini-2.5-flash``를 항상 먼저 쓴다. list_models()로 순서를 바꾸지 않는다.

    ``genai`` 인자는 기존 호출부 호환용이며 선택 순서에 사용하지 않는다.
    """
    del genai  # 재현성을 위해 list_models 결과를 앞에 두지 않음
    tail = static_tail or GEMINI_MODEL_TRY_ORDER
    merged: list[str] = []
    seen: set[str] = set()
    skip_primary = time.time() < _PRIMARY_SKIP_UNTIL
    for n in (GEMINI_PRIMARY_MODEL, *tail):
        if skip_primary and n == GEMINI_PRIMARY_MODEL:
            continue
        if n and n not in seen:
            seen.add(n)
            merged.append(n)
    if skip_primary:
        _log.warning(
            "Gemini primary skipped (cooldown after 429/unavailable); using fallback first"
        )
    return merged


def gemini_safety_settings_block_none() -> list:
    """실습·공구·기계 묘사가 안전 필터에 걸려 빈 응답이 나오지 않도록 전 카테고리 BLOCK_NONE."""
    try:
        from google.generativeai.types import HarmBlockThreshold, HarmCategory

        t = HarmBlockThreshold.BLOCK_NONE
        out: list = []
        for attr in (
            "HARM_CATEGORY_HARASSMENT",
            "HARM_CATEGORY_HATE_SPEECH",
            "HARM_CATEGORY_SEXUALLY_EXPLICIT",
            "HARM_CATEGORY_DANGEROUS_CONTENT",
        ):
            cat = getattr(HarmCategory, attr, None)
            if cat is not None:
                out.append({"category": cat, "threshold": t})
        return out
    except Exception:
        return []


def extract_generate_content_text(response) -> str:
    """``response.text``만 쓰지 않고 candidates/parts를 훑어 본문을 수집한다(차단·빈 후보 대비).

    Gemini 2.x thinking 모델의 ``thought`` 파트는 제외하고 최종 답변 텍스트만 모은다.
    """
    if response is None:
        return ""

    def _part_text(part) -> str:
        # thinking/reasoning 파트는 화면에 쓰지 않음
        if getattr(part, "thought", False):
            return ""
        return getattr(part, "text", None) or ""

    chunks: list[str] = []
    try:
        for cand in getattr(response, "candidates", None) or []:
            content = getattr(cand, "content", None)
            if content is None:
                continue
            for part in getattr(content, "parts", None) or []:
                t = _part_text(part)
                if t:
                    chunks.append(t)
    except Exception:
        pass
    if chunks:
        return "".join(chunks).strip()
    try:
        return (response.text or "").strip()
    except (ValueError, AttributeError, TypeError):
        pass
    try:
        for part in getattr(response, "parts", None) or []:
            t = _part_text(part)
            if t:
                chunks.append(t)
    except Exception:
        pass
    return "".join(chunks).strip()


def get_gemini_model(genai, model_name: str | None = None):
    """GenerativeModel 생성.

    - ``model_name``이 있으면 해당 이름만 시도하고, 실패 시 ``None``을 반환한다.
    - ``model_name``이 없으면 ``gemini-2.5-flash``를 먼저 시도하고,
      실패 시에만 정적 fallback 목록을 사용한다.
    """
    if model_name:
        try:
            return genai.GenerativeModel(model_name)
        except Exception:
            return None
    try:
        import streamlit as st

        _st = st
    except ImportError:
        _st = None
    for mn in resolved_gemini_model_candidates(genai):
        try:
            return genai.GenerativeModel(mn)
        except Exception:
            continue
    msg = "사용 가능한 Gemini 모델을 찾을 수 없습니다. API 키 상태를 확인하세요."
    if _st is not None:
        _st.error(msg)
        _st.stop()
    raise RuntimeError(msg)


def _finish_reason_is_max_tokens(finish_reason) -> bool:
    """finish_reason이 MAX_TOKENS(잘림)인지 판별."""
    if finish_reason is None:
        return False
    s = str(finish_reason).upper()
    return "MAX_TOKEN" in s or s.endswith("2") or s == "2"


def gemini_generate_text(genai, prompt: str, *, generation_config: dict | None = None) -> str | None:
    """generateContent 지원 모델을 순서대로 시도. 전부 실패 시 None.

    Gemini 2.x에서 ``max_output_tokens``가 부족하면 문장 중간에 끊긴 텍스트가
    반환될 수 있다. 그런 잘림(MAX_TOKENS) 응답은 다음 모델로 넘기고,
    모두 잘리기만 하면 그중 가장 긴 후보를 반환한다.
    """
    gc = dict(generation_config or {})
    # 호출부에서 너무 작게 준 경우 thinking 모델에서 본문이 잘리므로 하한 보정
    try:
        mot = int(gc.get("max_output_tokens") or 0)
    except (TypeError, ValueError):
        mot = 0
    if 0 < mot < 512:
        gc["max_output_tokens"] = 1024
    safety = gemini_safety_settings_block_none()
    kwargs: dict = {"generation_config": gc}
    if safety:
        kwargs["safety_settings"] = safety
    truncated_best: str | None = None
    last_err = ""
    for name in resolved_gemini_model_candidates(genai):
        try:
            model = get_gemini_model(genai, name)
            if model is None:
                last_err = f"{name}: GenerativeModel init failed"
                if name == GEMINI_PRIMARY_MODEL:
                    _log.warning("Gemini primary unavailable: %s", last_err)
                continue
            response = model.generate_content(prompt, **kwargs)
            text = extract_generate_content_text(response)
            if not text:
                last_err = f"{name}: empty response"
                if name == GEMINI_PRIMARY_MODEL:
                    _log.warning("Gemini primary empty response")
                continue
            fr = None
            try:
                cands = getattr(response, "candidates", None) or []
                if cands:
                    fr = getattr(cands[0], "finish_reason", None)
            except Exception:
                fr = None
            if _finish_reason_is_max_tokens(fr):
                last_err = f"{name}: MAX_TOKENS truncated"
                if truncated_best is None or len(text) > len(truncated_best):
                    truncated_best = text
                if name == GEMINI_PRIMARY_MODEL:
                    _log.warning("Gemini primary truncated (MAX_TOKENS); trying fallback")
                continue
            _note_gemini_model(name, reason=last_err)
            return text
        except Exception as e:
            last_err = f"{name}: {e}"
            if name == GEMINI_PRIMARY_MODEL:
                _log.warning("Gemini primary failed: %s", e)
                if "429" in str(e) or "quota" in str(e).lower():
                    mark_primary_unavailable(str(e)[:180])
            continue
    if truncated_best:
        _note_gemini_model("truncated-fallback", reason=last_err)
    return truncated_best


def resolve_google_api_key(explicit: str | None = None) -> str | None:
    """Streamlit secrets 우선, 없으면 환경 변수."""
    if explicit is not None and str(explicit).strip():
        return str(explicit).strip()
    try:
        import streamlit as st

        if hasattr(st, "secrets") and st.secrets.get("GOOGLE_API_KEY"):
            return str(st.secrets["GOOGLE_API_KEY"]).strip()
    except Exception:
        pass
    return os.environ.get("GOOGLE_API_KEY")


# ── Gemini 비전: 업로드 이미지 리사이즈·JPEG 압축 (전송량·지연 감소) ─────────────────
VISION_MAX_IMAGE_SIDE: int = 1024
VISION_MAX_JPEG_BYTES: int = 500 * 1024


def pil_image_to_gemini_jpeg_bytes(im) -> bytes:
    """PIL 이미지를 최대 변 1024px 이하로 줄인 뒤 JPEG로 인코딩한다. 목표 용량 500KB 이하."""
    from PIL import Image

    img = im.convert("RGB")
    w, h = img.size
    max_side = VISION_MAX_IMAGE_SIDE
    if max(w, h) > max_side:
        r = max_side / float(max(w, h))
        img = img.resize(
            (max(1, int(round(w * r))), max(1, int(round(h * r)))),
            Image.Resampling.LANCZOS,
        )
    max_b = VISION_MAX_JPEG_BYTES
    best = b""
    q = 88
    while q >= 18:
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=int(q), optimize=True)
        data = buf.getvalue()
        best = data
        if len(data) <= max_b:
            return data
        q -= 12
    factor = 0.87
    while min(img.width, img.height) >= 160:
        img = img.resize(
            (max(1, int(img.width * factor)), max(1, int(img.height * factor))),
            Image.Resampling.LANCZOS,
        )
        for q in (78, 68, 58, 48, 38, 28, 20, 18):
            buf = io.BytesIO()
            img.save(buf, format="JPEG", quality=q, optimize=True)
            data = buf.getvalue()
            best = data
            if len(data) <= max_b:
                return data
    return best


def uploaded_files_to_gemini_pil_images(files: list) -> tuple[list, str]:
    """업로드 파일마다 Gemini 비전용 JPEG(500KB 이하 목표)로 압축한 PIL 목록과 핑거프린트를 반환한다.

    핑거프린트는 최종 JPEG 바이트열의 SHA-256(파일 구분자 포함)으로, 동일 사진 재업로드 시 동일 값이 된다.
    """
    from PIL import Image

    pils: list = []
    h = hashlib.sha256()
    for f in files:
        f.seek(0)
        raw = f.read()
        f.seek(0)
        try:
            src = Image.open(io.BytesIO(raw)).convert("RGB")
        except (OSError, ValueError):
            continue
        jpeg_bytes = pil_image_to_gemini_jpeg_bytes(src)
        if not jpeg_bytes:
            continue
        h.update(jpeg_bytes)
        h.update(b"\n---\n")
        pils.append(Image.open(io.BytesIO(jpeg_bytes)).convert("RGB"))
    if not pils:
        return [], ""
    return pils, h.hexdigest()


def pil_images_to_gemini_inline_parts(pil_images: list) -> list:
    """PIL 이미지를 Gemini ``generate_content``가 받는 ``inline_data`` Part dict 목록으로 변환한다.

    ``google-generativeai``는 ``{"inline_data": {"mime_type": "...", "data": <bytes>}}`` 형태를
    일반적으로 수용한다(Protobuf Blob). JPEG로 재인코딩해 픽셀 버퍼를 직접 넘기지 않는다.
    """
    from PIL import Image

    parts: list = []
    for img in pil_images or []:
        if img is None:
            continue
        im = img.convert("RGB").copy()
        im.load()
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=88, optimize=True)
        jpeg_bytes = buf.getvalue()
        if not jpeg_bytes:
            continue
        # Protobuf Blob.data는 bytes. (일부 예제는 base64 문자열을 쓰지만 SDK가 bytes를 기대하는 경우가 많다.)
        parts.append({"inline_data": {"mime_type": "image/jpeg", "data": jpeg_bytes}})
    return parts


def radar_scores_from_logs(logs: list[dict]) -> tuple[list[str], list[float]]:
    """일지 목록에서 역량 레이다용 축과 점수(0~100) 추출. 키워드 빈도 정규화."""
    axes = list(RADAR_AXES)
    text_all = " ".join(get_reflection_body(str(r.get("bsr", ""))) for r in logs)
    scores = [sum(text_all.count(k) for k in _RADAR_KEYWORDS[a]) for a in axes]
    if sum(scores) == 0:
        scores = [1, 1, 1, 1, 1]
    raw_max = max(scores)
    n_logs = len(logs)
    # 기록이 적을 때는 분모에 최소 기준(가상 '5회' 분량)을 두어 한 축이 쉽게 100점이 되지 않게 한다.
    if n_logs < RADAR_MIN_LOGS_FOR_FULL_SCALE:
        m = max(raw_max, RADAR_MIN_MAX_DENOMINATOR)
    else:
        m = max(raw_max, 1)
    values = [round(s / m * 100.0, 2) for s in scores]
    return axes, values


def extract_background_section(content: str) -> str:
    """What 또는 레거시 [배경] 구간. 없으면 전체를 사용 (사진-본문 대조용)."""
    rec = parse_reflection_record(content or "")
    for key in ("what", "legacy_background"):
        v = str(rec.get(key) or "").strip()
        if v:
            return v
    body = content or ""
    for tag in (_REFLECTION_SECTION_TAGS + (REFLECTION_META_TAG,)):
        if tag in body:
            body = body.split(tag, 1)[0]
    return body.strip() or (content or "").strip()


def extract_bsr_section(bsr_text: str, section: str) -> str:
    """
    일지 문자열에서 구간 본문을 추출한다.

    - 신규: ``What`` / ``So What`` / ``Now What`` (및 한글 별칭 경험·의미·적용)
    - 레거시: ``배경`` / ``해결`` / ``성과`` (기존 저장본 호환, 의미가 동일하다고 보지 않음)
    """
    rec = parse_reflection_record(bsr_text)
    alias = {
        "What": "what",
        "So What": "so_what",
        "Now What": "now_what",
        "경험": "what",
        "의미": "so_what",
        "적용": "now_what",
        "배경": "legacy_background",
        "해결": "legacy_solution",
        "성과": "legacy_reflection",
    }
    key = alias.get(section)
    if not key:
        return ""
    val = str(rec.get(key) or "").strip()
    if val:
        return val
    # 신규 일지를 옛 키로 요청하면 표시용으로만 대응 (1:1 의미 치환은 아님)
    if section == "배경":
        return str(rec.get("what") or "").strip()
    if section == "해결":
        return str(rec.get("so_what") or "").strip()
    if section == "성과":
        return str(rec.get("now_what") or rec.get("so_what") or "").strip()
    return ""


# ── What–So What–Now What 성찰 엔진 ────────────────────────────────
TASK_TYPES: tuple[str, ...] = (
    "troubleshooting",
    "measurement",
    "assembly",
    "design",
    "embedded_programming",
    "general",
)
REFLECTION_META_TAG = "[성찰메타]"
_REFLECTION_SECTION_TAGS: tuple[str, ...] = (
    "[What]",
    "[So What]",
    "[Now What]",
    "[경험]",
    "[의미]",
    "[적용]",
    "[배경]",
    "[해결]",
    "[성과]",
    REFLECTION_META_TAG,
)
_PROBLEM_SYMPTOM_RE = re.compile(
    r"켜지지\s*않|안\s*켜|동작하지\s*않|동작\s*하지\s*않|"
    r"안되|안\s*되|안됨|"
    r"나오지\s*않|안\s*나와|안나와|나타나지\s*않|"
    r"표시되지\s*않|표시가\s*안|"
    r"신호가\s*없|값이\s*안|"
    r"오류|불량|고장|쇼트|실패|오동작|"
    r"문제\s*가|문제가\s|문제점|"
    r"이상\s*이\s*발생|이상이\s*발생|이상했|이상\s*동|"
    r"멈췄|원인\s*분석"
)
_NO_PROBLEM_RE = re.compile(r"문제\s*없|이상\s*없|정상\s*동작|잘\s*됨|잘됨")
_MEASURE_KW = (
    "오실로", "oscillo", "파형", "멀티미터", "측정", "전압", "전류", "주파수",
    "계측", "메거", "프로브", "파형",
)
_ASSEMBLY_KW = ("납땜", "솔더", "조립", "장착", "배선", "기판", "PCB", "부품 삽입", "브레드")
_DESIGN_KW = ("회로도", "설계", "저항값", "부품 선정", "스키매틱", "시뮬레이션", "정수 선정")
_EMBED_KW = ("아두이노", "arduino", "mcu", "코딩", "펌웨어", "임베디드", "스케치", "디버깅", "마이크로")
_KNOWN_EQUIPMENT = (
    "오실로스코프", "멀티미터", "인두", "납땜기", "전원장치", "함수발생기",
    "아두이노", "PLC", "브레드보드", "PCB", "로직분석기",
)


def _text_has_problem(text: str) -> bool:
    """명시적 이상 증상. '점검' 단독은 troubleshooting으로 보지 않는다."""
    t = text or ""
    if _NO_PROBLEM_RE.search(t):
        return False
    compact = t.replace(" ", "")
    if "문제없" in compact:
        return False
    if _PROBLEM_SYMPTOM_RE.search(t):
        return True
    if "문제" in t:
        return True
    if re.search(r"원인\s*(확인|파악|분석)", t):
        return True
    return False


def _first_matching_keyword(text: str, keywords: tuple[str, ...]) -> bool:
    low = (text or "").lower()
    return any(k.lower() in low for k in keywords)


def _heuristic_task_type(memo: str, problem_occurred: bool) -> str:
    """NCS 능력단위와 독립. 문제 발생이 확정되면 troubleshooting이 최우선이다."""
    t = memo or ""
    if problem_occurred:
        return "troubleshooting"
    if _first_matching_keyword(t, _EMBED_KW):
        return "embedded_programming"
    if re.search(r"(장착|실장|납땜|조립)(?:을?\s*하|했|한|해|작업)", t) and not re.search(r"설계|레이아웃|라우팅",t):
        return "assembly"
    if _first_matching_keyword(t, _DESIGN_KW):
        return "design"
    if _first_matching_keyword(t, _MEASURE_KW):
        return "measurement"
    if _first_matching_keyword(t, _ASSEMBLY_KW):
        return "assembly"
    return "general"


def _photo_confidence_ok(conf: object) -> bool:
    """사진 인식 신뢰도가 질문의 '사실'로 쓸 만큼 높은지."""
    s = str(conf or "").strip().replace("%", "")
    if not s or s in ("—", "-", "없음", "미상"):
        return False
    try:
        return float(s) >= 70.0
    except ValueError:
        return "높" in s


def _equipment_from_inputs(memo: str, detected_tools: list | None) -> list[str]:
    found: list[str] = []
    seen: set[str] = set()
    blob = memo or ""
    blob_l = blob.lower()
    memo_type = _heuristic_task_type(blob, _text_has_problem(blob))

    def add(name: str) -> None:
        n = (name or "").strip()
        if not n or n in seen:
            return
        dummy = {"사진 없음", "이미지 로드 실패", "API 키 미설정", "분석 결과 없음", "이미지 분석 완료"}
        if n in dummy:
            return
        seen.add(n)
        found.append(n)

    for eq in _KNOWN_EQUIPMENT:
        if eq.lower() in blob_l or eq in blob:
            add(eq)
    if "오실로" in blob and "오실로스코프" not in seen:
        add("오실로스코프")

    for d in detected_tools or []:
        if not isinstance(d, dict):
            continue
        name = str(d.get("객체") or d.get("name") or "").strip()
        if not name or not _photo_confidence_ok(d.get("신뢰도")):
            continue
        if name in blob or name.lower() in blob_l:
            add(name)
        elif memo_type == "general":
            # 메모가 빈약할 때만 고신뢰 사진 장비를 보조 근거로 사용
            add(name)
    return found[:8]


def _task_label_from_memo(memo: str, task_type: str) -> str:
    s = re.sub(r"\s+", " ", (memo or "").strip())
    if s:
        return s[:80]
    return {
        "troubleshooting": "문제 확인 작업",
        "measurement": "측정 작업",
        "assembly": "조립 작업",
        "design": "회로 설계 작업",
        "embedded_programming": "임베디드 프로그래밍 작업",
        "general": "전자 실무 작업",
    }.get(task_type, "실습 작업")


def heuristic_practice_analysis(
    memo: str,
    detected_tools: list | None = None,
    ncs_unit: str = "",
) -> dict[str, Any]:
    """API 없이 메모·인식 장비만으로 안정적인 분석 JSON을 만든다."""
    raw = (memo or "").strip()
    problem = _text_has_problem(raw)
    task_type = _heuristic_task_type(raw, problem)
    equipment = _equipment_from_inputs(raw, detected_tools)
    task = _task_label_from_memo(raw, task_type)
    focus = {
        "troubleshooting": "원인 확인 순서와 판단 이유",
        "measurement": "측정값·파형을 정상으로 본 기준",
        "assembly": "작업 품질을 높이기 위해 신경 쓴 점",
        "design": "회로·부품을 선택한 조건",
        "embedded_programming": "의도대로 동작하는지 확인한 방법",
        "general": "결과에 영향을 준 작업 방법이나 판단",
    }.get(task_type, "작업 판단 기준")
    evidence = raw[:180] if raw else "(학생 입력 없음)"
    return {
        "task_type": task_type,
        "problem_occurred": bool(problem),
        "task": task,
        "equipment": equipment,
        "ncs_unit": (ncs_unit or "").strip(),
        "evidence": evidence,
        "reflection_focus": focus,
        "raw_input": raw,
        "image_analysis": _detected_object_names(detected_tools),
    }


# ── 실습 입력 적합성 (성찰 질문 진입 전 게이트) ────────────────────────
_PRACTICE_VALIDITY_SUGGESTION = "오늘 어떤 작업을 했는지 조금 더 구체적으로 작성해주세요."
_WEAK_PRACTICE_TOKENS: frozenset[str] = frozenset(
    {
        "오늘", "어제", "그제", "이번", "저번", "그냥", "진짜", "너무", "조금",
        "많이", "아주", "정말", "약간", "좀", "것", "내용", "기록", "실습",
        "작업", "수행", "시간", "수업", "학교", "선생님", "쌤", "했다", "했어",
        "함", "한", "것같", "같아요", "임", "음", "어", "아",
    }
)
_PRACTICE_ACTION_MARKERS: tuple[str, ...] = (
    "조립", "측정", "확인", "배선", "납땜", "솔더", "점검", "설계", "코딩",
    "디버깅", "디버그", "연결", "결선", "해결", "분석", "사용", "만졌", "꽂",
    "고쳤", "고침", "수리", "봤다", "보았", "재봤", "찍었", "돌렸", "작성",
    "구성", "설치", "장착", "시운전", "동작", "인가", "차단", "라우팅",
    "프로그램", "업로드", "플래시", "시험", "검사", "파악", "원인", "교체",
    "수정", "조정", "튜닝", "시뮬레이션", "해석", "관측", "계측", "인두",
    "점퍼", "프로브", "파형", "전압", "전류", "주파수", "신호",
)
_EMOTION_OR_FILLER_RE = re.compile(
    r"(힘들|어렵|짜증|귀찮|재미없|졸려|사랑|보고싶|몰라|모름|모르|"
    r"잘했|잘함|잘한|최고|굿|좋아요|사랑해|행복|슬프|화나|피곤|멘트)"
)
_LAUGHTER_RE = re.compile(r"[ㅋㅎㅠㅜㄱ]+")
_NON_CONTENT_RE = re.compile(r"[^\w가-힣]+", re.UNICODE)
_practice_tech_keywords_cache: frozenset[str] | None = None


def _practice_tech_keywords() -> frozenset[str]:
    """NCS·용어집·구어체에서 가져온 실무 기술 키워드. 약한 일반어는 제외."""
    global _practice_tech_keywords_cache
    if _practice_tech_keywords_cache is not None:
        return _practice_tech_keywords_cache
    words: set[str] = set(_KNOWN_EQUIPMENT)
    words.update(
        {
            "회로", "세그먼트", "7세그먼트", "브레드보드", "점퍼선", "기판",
            "PCB", "IC", "저항", "콘덴서", "다이오드", "트랜지스터", "납땜",
            "오실로스코프", "오실로", "멀티미터", "기능사", "전자기능사",
        }
    )
    try:
        from constants import COLLOQUIAL_TO_NCS, GLOSSARY, NCS_DB

        for meta in NCS_DB.values():
            for kw in meta.get("keywords") or []:
                k = str(kw or "").strip()
                if len(k) >= 2:
                    words.add(k)
        words.update(str(k) for k in GLOSSARY.keys() if len(str(k)) >= 2)
        for phrases, _, _ in COLLOQUIAL_TO_NCS:
            for p in phrases:
                k = str(p or "").strip()
                if len(k) >= 2:
                    words.add(k)
    except Exception:
        pass
    words -= _WEAK_PRACTICE_TOKENS
    _practice_tech_keywords_cache = frozenset(words)
    return _practice_tech_keywords_cache


def _normalize_practice_input(text: str) -> str:
    t = (text or "").strip()
    t = t.replace("\u200b", "")
    t = re.sub(r"\s+", " ", t)
    return t


def _empty_validity(
    *,
    is_valid: bool,
    reason: str,
    missing: list[str] | None = None,
    suggestion: str = _PRACTICE_VALIDITY_SUGGESTION,
    source: str = "rule",
    confidence: str = "",
) -> dict[str, Any]:
    return {
        "is_valid": bool(is_valid),
        "reason": reason,
        "missing": list(missing or []),
        "suggestion": suggestion,
        "source": source,
        "confidence": confidence,
    }


def _rule_based_practice_input_check(text: str) -> dict[str, Any]:
    """글자 수가 아니라 실무 행위·기술 맥락 유무로 1차 판정한다."""
    raw = _normalize_practice_input(text)
    if not raw:
        return _empty_validity(
            is_valid=False,
            reason="실제 수행 작업을 확인하기 어려움",
            missing=["수행 작업"],
            confidence="high_invalid",
        )

    compact = re.sub(r"\s+", "", raw)
    laughter_stripped = _LAUGHTER_RE.sub("", compact)
    if not laughter_stripped or _NON_CONTENT_RE.sub("", laughter_stripped) == "":
        return _empty_validity(
            is_valid=False,
            reason="실제 수행 작업을 확인하기 어려움",
            missing=["수행 작업"],
            confidence="high_invalid",
        )

    lowered = raw
    tech_hits = [kw for kw in _practice_tech_keywords() if kw and kw in lowered]
    action_hits = [a for a in _PRACTICE_ACTION_MARKERS if a in lowered]
    emotion_hit = bool(_EMOTION_OR_FILLER_RE.search(lowered))

    # 기술 키워드·행위 동사가 전혀 없고 감정/반응만 있으면 고신뢰 부적합
    if not tech_hits and not action_hits:
        return _empty_validity(
            is_valid=False,
            reason="실제 수행 작업을 확인하기 어려움",
            missing=["수행 작업"],
            confidence="high_invalid",
        )

    if emotion_hit and not tech_hits:
        return _empty_validity(
            is_valid=False,
            reason="실습·직무 맥락을 확인하기 어려움",
            missing=["수행 작업", "실습/직무 맥락"],
            confidence="high_invalid",
        )

    if tech_hits and action_hits:
        return _empty_validity(
            is_valid=True,
            reason="수행 작업과 실습 맥락이 식별됨",
            missing=[],
            suggestion="",
            confidence="high_valid",
        )

    missing: list[str] = []
    if not action_hits:
        missing.append("수행 작업")
    if not tech_hits:
        missing.append("실습/직무 맥락")
    return _empty_validity(
        is_valid=False,
        reason="실제 수행한 작업을 특정하기 어려움",
        missing=missing or ["수행 작업"],
        confidence="uncertain",
    )


def _gemini_practice_input_validity(text: str, *, api_key: str | None = None) -> dict[str, Any] | None:
    key = resolve_google_api_key(api_key)
    if not key:
        return None
    prompt = f"""공업고등학교 전기·전자과 학생의 실습 기록이다.
핵심 질문: 현재 입력으로 실제 수행한 실무 경험을 식별할 수 있는가?

판단 기준:
- 실제 수행한 작업이 파악되는가
- 학생이 무엇을 했는지 식별 가능한가
- 실습/직무 맥락과 관련된 내용인가
- 지나치게 의미 없는 입력이 아닌가
글자 수만으로 판단하지 마라.

적합 예: "전자기능사 회로 조립 후 7세그먼트가 정상적으로 동작하지 않아 배선을 확인하고 오실로스코프로 신호를 측정했다."
부적합 예: "오늘 힘들었다.", "잘했다.", "ㅋㅋㅋㅋ", "몰라요.", "선생님 사랑해요."

사진이 있다는 가정으로 적합 판정하지 마라. 텍스트만 본다.

JSON만 출력:
{{"is_valid": false, "reason": "실제 수행 작업을 확인하기 어려움", "missing": ["수행 작업"], "suggestion": "오늘 어떤 작업을 했는지 조금 더 구체적으로 작성해주세요."}}

[학생 입력]
{(text or '')[:2000]}
"""
    try:
        import google.generativeai as genai

        genai.configure(api_key=key)
        raw = gemini_generate_text(
            genai,
            prompt,
            generation_config={
                "temperature": 0.1,
                "max_output_tokens": 512,
                "response_mime_type": "application/json",
            },
        )
        parsed = _parse_analysis_json(raw or "")
        if parsed is None:
            return None
        is_valid = bool(parsed.get("is_valid"))
        missing = parsed.get("missing")
        if not isinstance(missing, list):
            missing = ["수행 작업"] if not is_valid else []
        missing = [str(x) for x in missing if str(x).strip()]
        reason = str(parsed.get("reason") or "").strip()
        if not reason:
            reason = (
                "수행 작업과 실습 맥락이 식별됨"
                if is_valid
                else "실제 수행 작업을 확인하기 어려움"
            )
        suggestion = str(parsed.get("suggestion") or "").strip()
        if not is_valid and not suggestion:
            suggestion = _PRACTICE_VALIDITY_SUGGESTION
        return _empty_validity(
            is_valid=is_valid,
            reason=reason,
            missing=missing,
            suggestion=suggestion if not is_valid else "",
            source="gemini",
            confidence="llm",
        )
    except Exception:
        return None


def check_practice_input_validity(
    text: str,
    *,
    has_photo: bool = False,
    api_key: str | None = None,
    use_llm: bool = True,
) -> dict[str, Any]:
    """실습내용으로 실제 수행 경험을 식별할 수 있는지 판정한다.

    사진 유무는 오류 사유가 아니다. 사진이 있어도 텍스트가 불충분하면 부적합.
    1차 규칙 검사 후, 고신뢰 부적합이 아니면 Gemini 맥락 검사를 이어서 수행한다.
    """
    rule = _rule_based_practice_input_check(text)
    # 사진만으로 적합 판정하지 않는다. has_photo는 분기용 메타만 남긴다.
    rule["has_photo"] = bool(has_photo)

    if rule.get("confidence") == "high_invalid":
        rule["source"] = "rule"
        return rule

    if use_llm:
        llm = _gemini_practice_input_validity(text, api_key=api_key)
        if llm is not None:
            llm["has_photo"] = bool(has_photo)
            llm["source"] = "rule+gemini"
            # 규칙이 고신뢰 적합이어도 Gemini가 맥락 부족으로 보면 보완 요청
            if not llm.get("is_valid"):
                return llm
            if rule.get("confidence") == "high_valid" or llm.get("is_valid"):
                llm["is_valid"] = True
                return llm

    if rule.get("confidence") == "high_valid":
        rule["source"] = "rule"
        return rule

    # 불확실하고 LLM을 쓸 수 없으면 보완 요청 (성찰로 바로 넘기지 않음)
    rule["is_valid"] = False
    rule["source"] = "rule"
    if not rule.get("suggestion"):
        rule["suggestion"] = _PRACTICE_VALIDITY_SUGGESTION
    return rule


def resolve_practice_analysis_mode(*, is_valid: bool, has_photo: bool) -> str:
    """A/B/C/D 분기. need_text | text | multimodal."""
    if not is_valid:
        return "need_text"
    return "multimodal" if has_photo else "text"


_PHOTO_DETECT_SENTINELS = frozenset(
    {
        "사진 없음",
        "이미지 로드 실패",
        "API 키 미설정",
        "분석 결과 없음",
        "이미지 분석 완료",
    }
)
PHOTO_TEXT_RELEVANCE_NOTICE = (
    "등록한 사진이 작성한 실습내용과 관련된 자료인지 확인해주세요. "
    "필요하면 사진을 변경하거나 사진 없이 진행할 수 있습니다."
)


def _detected_object_names(detected_tools: list | None) -> list[str]:
    names: list[str] = []
    for item in detected_tools or []:
        if isinstance(item, dict):
            name = str(item.get("객체") or item.get("name") or "").strip()
        else:
            name = str(item or "").strip()
        if name and name not in _PHOTO_DETECT_SENTINELS:
            names.append(name)
    return names


def _photo_text_domain_mismatch(photo_blob: str, text: str) -> bool:
    """사진·본문이 명백히 다른 직무 영역일 때만 True. 관련하다고 가정하지 않는다."""
    plc_photo = any(k in photo_blob for k in ("PLC", "래더", "시퀀스"))
    plc_text = sum(1 for k in ("PLC", "래더", "시퀀스") if k in text)
    inv_text = sum(1 for k in ("인버터", "VFD") if k in text)
    if plc_photo and inv_text >= 1 and plc_text == 0:
        return True
    inv_photo = "인버터" in photo_blob
    if inv_photo and plc_text >= 1 and inv_text == 0:
        return True
    return False


def assess_photo_text_relevance(
    text: str,
    detected_tools: list | None = None,
    suggested_unit: str = "",
) -> dict[str, Any]:
    """이미 끝난 사진 분석(객체·추천 단위)과 실습내용만으로 관련성을 본다.

    Gemini를 추가 호출하지 않는다. 관련 없으면 증거로 쓰지 말고 경고만 한다.
    """
    names = _detected_object_names(detected_tools)
    memo = _normalize_practice_input(text)
    tech = _practice_tech_keywords()
    photo_blob = " ".join([*names, suggested_unit or ""])
    photo_tech = {k for k in tech if k and k in photo_blob}
    text_tech = {k for k in tech if k and k in memo}
    payload = {
        "is_related": False,
        "used_as_evidence": False,
        "reason": "",
        "source": "detected+text",
        "detected": names,
    }
    if not names:
        payload["reason"] = "사진에서 실습 장면을 확인하기 어려움"
        return payload
    if _photo_text_domain_mismatch(photo_blob, memo):
        payload["reason"] = "사진과 실습내용의 직무 영역이 다름"
        return payload
    memo_l = memo.lower()
    name_hit = False
    for n in names:
        if n in memo or n.lower() in memo_l:
            name_hit = True
            break
        if len(n) >= 3 and n[:3] in memo:
            name_hit = True
            break
    overlap = bool(photo_tech & text_tech)
    if name_hit or overlap:
        payload["is_related"] = True
        payload["used_as_evidence"] = True
        payload["reason"] = "사진에서 확인된 장비·장면이 실습내용과 맞음"
        return payload
    if not photo_tech:
        payload["reason"] = "사진에서 실습 장비·장면을 확인하기 어려움"
        return payload
    payload["reason"] = "사진과 실습내용의 관련성이 낮음"
    return payload


# ── So What / Now What 응답 적합성 (Turn 내부 보조 스캐폴딩) ─────────
TURN_SUPPORT_MAX = 2

_SO_WHAT_ACTION_MARKERS: tuple[str, ...] = (
    "확인", "측정", "비교", "점검", "판단", "선택", "진단", "배선", "봤",
    "보았", "살폈", "관찰", "대조", "좁혔", "찾았", "해결", "사용", "적용",
    "모았", "분류", "정리", "나눴", "나누", "배치", "연결",
)
_SO_WHAT_CRITERIA_MARKERS: tuple[str, ...] = (
    "기준", "이유", "때문에", "위해", "예상", "정상", "비교", "순서",
    "먼저", "방법", "값", "지점", "부분", "그래서", "판단",
    "이름", "번호", "규격", "표시", "종류",
)
_SO_WHAT_VAGUE_RE = re.compile(
    r"그냥\s*(봤|보았|했)|잘\s*봤|몰라요|몰라[\s.]|모르겠어|대충|적당히|별거|"
    r"그냥\s*네이밍|정리만\s*한"
)
_NOW_WHAT_VAGUE_RE = re.compile(
    r"잘하(겠|ㄹ게|겠습니다)|잘할게|잘할께|조심하|열심히|더\s*잘\s*하|노력하|"
    r"실수\s*안|다음엔\s*잘|다음에는\s*잘|"
    r"그냥\s*순서|순서대로\s*하면\s*되지|그냥\s*하면|더\s*열심히|"
    r"모르겠어|모르겠어용|몰라요|몰라[\s.…]|잘\s*모르겠"
)
_NOW_WHAT_APPLY_MARKERS: tuple[str, ...] = (
    "다음", "앞으", "적용", "보완", "개선", "전이", "다음에", "다음번",
)
_NOW_WHAT_CONCRETE_MARKERS: tuple[str, ...] = (
    "순서", "먼저", "측정", "확인", "비교", "정리", "점검", "전원",
    "입력", "출력", "예상", "계획", "단계", "방법",
)


def _turn_eval_payload(
    *,
    is_sufficient: bool,
    reason: str,
    feedback: str = "",
    example_hint: str = "",
    followup_question: str = "",
    source: str = "rule",
) -> dict[str, Any]:
    return {
        "is_sufficient": bool(is_sufficient),
        "reason": (reason or "").strip(),
        "feedback": (feedback or "").strip(),
        "example_hint": (example_hint or "").strip(),
        "followup_question": (followup_question or "").strip(),
        "source": source,
    }


def _allowed_reflection_blob(answer: str, question: str, analysis: dict[str, Any] | None) -> str:
    ana = analysis if isinstance(analysis, dict) else {}
    return " ".join(
        [
            str(answer or ""),
            str(question or ""),
            str(ana.get("raw_input") or ""),
            str(ana.get("task") or ""),
            " ".join(str(x) for x in (ana.get("equipment") or [])),
        ]
    )


def _support_invents_unknown(text: str, allowed_blob: str) -> bool:
    """학생 입력·질문에 없는 장비명을 예시/재질문에 넣었는지."""
    blob = allowed_blob or ""
    for eq in _KNOWN_EQUIPMENT:
        if eq and eq in (text or "") and eq not in blob:
            return True
    return False


def _student_quoted_phrase(answer: str) -> str:
    """피드백에 넣을 학생 원표현. 없으면 빈 문자열."""
    a = re.sub(r"\s+", " ", (answer or "").strip())
    a = re.sub(r"^(몰라요?\.?\s*|모르겠(?:어요|다)\.?\s*)", "", a)
    for pat in (
        r"네이밍[^\s,.!?]*대로",
        r"순서대로",
        r"이름과\s*규격(?:\s*번호)?",
        r"규격\s*번호",
    ):
        m = re.search(pat, a)
        if m:
            return m.group(0).strip()[:36]
    a = re.sub(r"^그냥\s+", "", a)
    part = re.split(r"[.,!?]", a)[0].strip()
    if 4 <= len(part) <= 36:
        return part
    return part[:28] if part else ""


def extract_answer_elements(answer: str) -> dict[str, str]:
    """학생 답에서 연구·질문 생성용 핵심요소를 추출한다. 없는 내용은 만들지 않는다."""
    a = re.sub(r"\s+", " ", (answer or "").strip())
    out = {"action": "", "criterion": "", "method": "", "reason": "", "result": ""}
    if not a:
        return out
    if "이름" in a and "규격" in a:
        out["criterion"] = "부품 이름과 규격 번호" if "번호" in a else "부품 이름과 규격"
    elif "규격" in a:
        out["criterion"] = "규격 번호" if "번호" in a else "규격"
    elif "이름" in a:
        out["criterion"] = "부품 이름"
    elif "표시" in a:
        out["criterion"] = "표시"
    elif "기준" in a:
        out["criterion"] = "판단 기준"
    if any(k in a for k in ("모았", "분류", "정리", "나누")):
        out["action"] = "같은 종류끼리 분류" if "종류" in a else "정리"
    elif any(k in a for k in ("확인", "측정", "점검", "비교")):
        out["action"] = "확인·비교" if "비교" in a else "확인"
    if "보고" in a or "확인" in a:
        out["method"] = out["criterion"] or "확인한 정보"
    if "때문에" in a or "이유" in a:
        out["reason"] = "선택 이유"
    if "종류" in a:
        out["result"] = "같은 종류끼리 모음"
    return out


def resolve_so_what_focus(analysis: dict[str, Any] | None) -> dict[str, Any]:
    """task_type별 So What 질문 초점. 학생 입력에 없는 사실은 넣지 않는다."""
    ana = analysis if isinstance(analysis, dict) else {}
    t = str(ana.get("task_type") or "general")
    foci = {
        "troubleshooting": ["원인 판단", "이상 징후 확인", "점검 순서", "판단 근거"],
        "measurement": ["측정 항목", "정상/비정상 판단 기준", "비교 대상", "측정 결과 해석"],
        "assembly": ["작업/조립 상태", "확인 기준", "작업 순서", "품질 판단 근거"],
        "design": ["선택 이유", "대안 비교", "설계 조건", "의사결정 근거"],
        "embedded_programming": ["동작 확인 방법", "수정 근거", "조건/값 확인", "코드 변경 이유"],
        "general": ["수행 과정에서 중요하게 본 부분", "판단 또는 선택 이유", "경험에서 알게 된 점"],
    }
    return {
        "task_type": t,
        "foci": list(foci.get(t, foci["general"])),
        "problem_occurred": bool(ana.get("problem_occurred")),
    }


def _so_what_fallback_support(answer: str, analysis: dict[str, Any] | None, question: str) -> dict[str, str]:
    allowed = _allowed_reflection_blob(answer, question, analysis)
    phrase = _student_quoted_phrase(answer)
    if "전압" in (answer or "") or "전압" in allowed:
        quoted = f"‘{phrase}’ 부분을 조금 더 살펴볼까요? " if phrase else ""
        return {
            "feedback": (
                f"{quoted}어느 지점의 전압을 확인했고 어떤 값을 기준으로 판단했는지 "
                "조금만 더 떠올려보세요."
            ),
            "example_hint": "전원부가 약 ○○인지 확인한 뒤 다음 신호를 확인했는지 생각해보세요.",
            "followup_question": "어느 지점의 전압을 확인했고, 무엇을 기준으로 정상 여부를 판단했나요?",
        }
    if ("부터" in (answer or "") and "배치" in allowed) or (
        "배치" in (answer or "") and re.search(r"기준", question or "")
    ):
        quoted = phrase or (answer or "").strip()[:20]
        return {
            "feedback": (
                f"‘{quoted}’ 부분에서 순서를 정한 기준이 궁금해요. "
                "전원선을 먼저 배치한 이유나 그 다음 부품을 정할 때 "
                "어떤 기준을 사용했는지 조금 더 설명해보세요."
            ),
            "example_hint": (
                "예: 전원부를 먼저 배치한 뒤 신호 흐름이나 "
                "부품 연결 관계를 고려했는지 떠올려볼 수 있습니다."
            ),
            "followup_question": (
                "전원선을 먼저 배치한 이유는 무엇이고, "
                "다음 부품의 위치는 어떤 기준으로 정했나요?"
            ),
        }
    if phrase and ("네이밍" in phrase or "이름" in (answer or "") or "정리" in (answer or "")):
        return {
            "feedback": (
                f"‘{phrase}’ 부분을 조금 더 살펴볼까요? "
                "그렇다면 재료를 나눌 때 이름이나 표시 중 "
                "어떤 정보를 보고 같은 종류라고 판단했는지 조금만 더 떠올려보세요."
            ),
            "example_hint": (
                "부품명, 규격, 번호, 사용 용도처럼 "
                "실제로 구분할 때 확인했던 정보가 있었는지 생각해보세요."
            ),
            "followup_question": "재료의 어떤 표시를 보고 같은 종류라고 판단해 정리했나요?",
        }
    quoted = f"‘{phrase}’ 부분을 조금 더 살펴볼까요? " if phrase else ""
    return {
        "feedback": (
            f"{quoted}그때 어떤 기준이나 정보를 보고 그렇게 판단했는지 "
            "조금만 더 떠올려보세요."
        ),
        "example_hint": (
            "확인한 표시, 순서, 값처럼 "
            "실제로 구분하거나 판단할 때 본 정보가 있었는지 생각해보세요."
        ),
        "followup_question": "어떤 정보를 보고 그렇게 판단했나요?",
    }


def _now_what_fallback_support(answer: str = "", turn1_answer: str = "") -> dict[str, str]:
    phrase = _student_quoted_phrase(answer)
    if re.search(r"모르|몰라", answer or ""):
        return {
            "feedback": "아직 다음 실습에서 적용할 방법이 구체적으로 나타나지 않았어요.",
            "example_hint": (
                "이번에 사용한 배치 기준 중 계속 사용할 점이나 "
                "바꿔보고 싶은 점을 하나 떠올려보세요."
            ),
            "followup_question": (
                "다음에 비슷한 회로도를 그린다면 "
                "부품을 어떤 순서나 기준으로 배치해보고 싶나요?"
            ),
        }
    if phrase and "순서" in (answer or ""):
        return {
            "feedback": (
                f"‘{phrase}’고 생각했네요. "
                "그 순서를 어떤 기준으로 정하면 다음에 재료를 찾기 쉬울지 "
                "한 단계만 더 구체화해보세요."
            ),
            "example_hint": (
                "종류 → 규격 → 번호처럼 "
                "자신이 실제로 사용할 수 있는 정리 순서를 생각해볼 수 있습니다."
            ),
            "followup_question": (
                "다음에는 재료를 어떤 기준의 순서로 배치하면 "
                "필요할 때 더 쉽게 찾을 수 있을까요?"
            ),
        }
    quoted = f"‘{phrase}’ 부분을 조금 더 살펴볼까요? " if phrase else ""
    return {
        "feedback": (
            f"{quoted}다음에 실제로 어떤 순서로 할 것인지 "
            "한 단계만 더 구체화해보세요."
        ),
        "example_hint": "예상값을 먼저 확인한 뒤 측정 순서를 정해 점검하는 식으로 생각해볼 수 있습니다.",
        "followup_question": "다음 실습에서는 어떤 순서로 확인하고 싶나요?",
    }


def _question_unmet_demands(question: str, answer: str) -> str:
    """질문이 요구한 핵심 요소가 답에 없으면 사유를 반환한다."""
    q = question or ""
    a = answer or ""
    if not q.strip() or not a.strip():
        return ""
    if re.search(r"기준|이유|왜\s", q):
        if not any(
            k in a
            for k in (
                "기준", "이유", "때문에", "위해", "보고", "따라", "고려",
                "흐름", "예상", "비교", "값", "정상",
            )
        ):
            return "질문이 요구한 판단 기준이 답에 없음"
    if re.search(r"어떻게 확인|어떤 방법|확인했", q):
        if not any(k in a for k in ("확인", "측정", "비교", "방법", "보고", "점검")):
            return "질문이 요구한 확인 방법이 답에 없음"
    return ""


def _rule_so_what_answer_check(answer: str, question: str = "") -> tuple[bool, str, str]:
    """(충분여부, 이유, confidence). confidence: high_insufficient | uncertain | high_sufficient."""
    a = re.sub(r"\s+", " ", (answer or "").strip())
    if not a:
        return False, "수행 행동과 판단 기준이 제시되지 않음", "high_insufficient"
    if len(re.sub(r"\s+", "", a)) < 8:
        return False, "답이 너무 짧아 판단 기준을 확인할 수 없음", "high_insufficient"
    if _SO_WHAT_VAGUE_RE.search(a) and not any(m in a for m in _SO_WHAT_CRITERIA_MARKERS):
        return False, "판단 기준이 구체적으로 제시되지 않음", "high_insufficient"
    if a.startswith("그냥") and not any(m in a for m in _SO_WHAT_CRITERIA_MARKERS):
        return False, "판단 기준이 구체적으로 제시되지 않음", "high_insufficient"
    unmet = _question_unmet_demands(question, a)
    if unmet:
        return False, unmet, "high_insufficient"
    has_action = any(m in a for m in _SO_WHAT_ACTION_MARKERS)
    has_criteria = any(m in a for m in _SO_WHAT_CRITERIA_MARKERS)
    if not has_action:
        return False, "수행 행동이 포함되지 않음", "high_insufficient"
    if not has_criteria:
        return False, "판단 기준 / 확인방법 / 선택이유가 구체적으로 제시되지 않음", "uncertain"
    return True, "수행 행동과 판단 기준이 구체적으로 제시됨", "high_sufficient"


def _rule_now_what_answer_check(answer: str) -> tuple[bool, str, str]:
    a = re.sub(r"\s+", " ", (answer or "").strip())
    if not a:
        return False, "향후 적용방법이 제시되지 않음", "high_insufficient"
    if _NOW_WHAT_VAGUE_RE.search(a):
        return False, "개선/보완 계획이 추상적임", "high_insufficient"
    has_apply = any(m in a for m in _NOW_WHAT_APPLY_MARKERS)
    has_concrete = any(m in a for m in _NOW_WHAT_CONCRETE_MARKERS)
    if not has_apply:
        return False, "현재 경험과 연결된 향후 적용이 드러나지 않음", "uncertain"
    if not has_concrete:
        return False, "실제 행동 수준의 적용방법이 구체적이지 않음", "high_insufficient"
    return True, "향후 적용방법과 보완 계획이 구체적으로 제시됨", "high_sufficient"


def _gemini_turn_answer_eval(prompt: str, *, api_key: str | None = None) -> dict[str, Any] | None:
    key = resolve_google_api_key(api_key)
    if not key:
        return None
    try:
        import google.generativeai as genai

        genai.configure(api_key=key)
        raw = gemini_generate_text(
            genai,
            prompt,
            generation_config={
                "temperature": 0.15,
                "max_output_tokens": 768,
                "response_mime_type": "application/json",
            },
        )
        parsed = _parse_analysis_json(raw or "")
        if parsed is None:
            return None
        return _turn_eval_payload(
            is_sufficient=bool(parsed.get("is_sufficient")),
            reason=str(parsed.get("reason") or "").strip(),
            feedback=str(parsed.get("feedback") or "").strip(),
            example_hint=str(parsed.get("example_hint") or "").strip(),
            followup_question=str(parsed.get("followup_question") or "").strip(),
            source="gemini",
        )
    except Exception:
        return None


def _ground_turn_eval_fields(result: dict[str, Any], allowed_blob: str, fallback: dict[str, str]) -> dict[str, Any]:
    out = dict(result)
    for field in ("feedback", "example_hint", "followup_question"):
        text = str(out.get(field) or "").strip()
        if not text or _support_invents_unknown(text, allowed_blob):
            out[field] = fallback.get(field, "")
        else:
            out[field] = text
    if out.get("is_sufficient"):
        out["feedback"] = ""
        out["example_hint"] = ""
        out["followup_question"] = ""
    return out


def _wiring_focus(analysis, question=""):
    text = str((analysis or {}).get("raw_input") or "") + " " + question
    return "회로도" in text and bool(re.search(r"배선|전원선|신호선|핀 위치", text))


def _explained_comparison(answer):
    # Require an actual reference, a specific object and a completed comparison.
    a = re.sub(r"\s+", "", answer)
    return (bool(re.search(r"회로도|도면|데이터시트|설계값|기준값", a))
            and bool(re.search(r"핀위치|핀번호|전원핀|전원선|신호선|배선|연결상태|단자", a))
            and bool(re.search(r"(대조|비교)(했|하였|해보|해서|해봤|한뒤|하여)", a))
            and not re.search(r"(안|못)(대조|비교)|(대조|비교)(하지않|하지못|못|안했|했는지모르)", a))


def evaluate_so_what_answer(
    answer: str,
    analysis: dict[str, Any] | None = None,
    question: str = "",
    *,
    api_key: str | None = None,
    use_llm: bool = True,
) -> dict[str, Any]:
    """So What 답이 실무 경험·수행 행동·판단 기준을 갖추었는지 판정한다.

    '좋은 답인가?'가 아니라 명시 기준만 본다. 완성 답안은 생성하지 않는다.
    """
    wiring = _wiring_focus(analysis, question)
    if wiring and _explained_comparison(answer) and not re.search(r"왜|이유|먼저", question):
        return _turn_eval_payload(is_sufficient=True, reason="비교 대상과 확인 방법을 설명했어요.",
            feedback="", example_hint="", followup_question="", source="rule")
    ok, reason, confidence = _rule_so_what_answer_check(answer, question)
    fallback = _so_what_fallback_support(answer, analysis, question)
    brief_wiring = wiring and not ok and len(answer.strip()) < 35 and bool(
        re.search(r"배선|연결|신호선|전원선", answer) and re.search(r"확인|점검|살펴|봤", answer)
    )
    if brief_wiring:
        memo = str((analysis or {}).get("raw_input") or "")
        detail = "회로도와 실제 배선을 비교할 때 어느 부분을 살펴봤나요?"
        if "전원선" in memo and "신호선" in memo:
            detail = "전원선과 신호선 중 하나를 골라, 회로도의 어느 부분과 비교했는지 알려 줄래요?"
        fallback = dict(feedback="배선을 확인했군요. 무엇을 기준으로 연결이 맞는지 판단했는지도 알려 주세요.",
            followup_question=detail,
            example_hint="확인한 선이나 핀의 위치를 떠올려 보세요.")
    allowed = _allowed_reflection_blob(answer, question, analysis)
    ana = analysis if isinstance(analysis, dict) else {}
    base = _turn_eval_payload(
        is_sufficient=ok,
        reason=reason,
        feedback="" if ok else fallback["feedback"],
        example_hint="" if ok else fallback["example_hint"],
        followup_question="" if ok else fallback["followup_question"],
        source="rule",
    )
    if not use_llm:
        return base

    prompt = f"""공업고 전기·전자과 실습 성찰(So What) 답변을 평가한다.
실습 사진에서 확인된 대상은 {ana.get('image_analysis') or []}이다. 질문에 나온 사진 속 장비가 있으면 피드백과 추가 질문도 그 장비에서 확인한 내용에 집중해라. 학생이 다른 작업을 구체적으로 설명하면 답변을 우선해라.
'좋은 답인가?'처럼 자유롭게 채점하지 마라. 아래 기준만 명시적으로 적용하라.

기준(모두 해당해야 충분):
- 실제 실무 경험과 관련됨
- 수행 행동이 포함됨
- 판단 기준 / 확인방법 / 선택이유 중 하나 이상 포함됨
- 지나치게 추상적이지 않음

불충분 예: "그냥 봤어요.", "그냥 전압을 봤어요."
충분 예: "전원 전압을 확인한 뒤 클럭과 출력 신호를 측정하여 예상값과 비교했다."

규칙:
- 완성 답안을 대신 쓰지 마라.
- 학생 입력에 없는 장비, 수치, 고장 원인을 만들지 마라. 모르는 값은 ○○로 두어라.
- 불충분하면 학생이 한 행동을 자연스러운 해요체로 짧게 인정하고 빠진 요소 하나만 짚어라. 답변을 직접 인용하거나 학생 답변이라는 표현을 쓰지 마라.
- feedback은 '좀 더 구체적으로 써주세요' 같은 일반 문구만 반복하지 마라.
- example_hint는 부분 사고 가이드이고 모범답안이 아니다.
- followup_question은 학생 표현을 반영한 한 문장 재질문.
- 충분하면 세 필드는 빈 문자열.

JSON만 출력:
{{"is_sufficient": false, "reason": "판단 기준이 구체적으로 제시되지 않음", "feedback": "...", "example_hint": "...", "followup_question": "..."}}

[실습내용]
{(ana.get('raw_input') or '')[:1500]}

[So What 질문]
{(question or '')[:500]}

[학생 답변]
{(answer or '')[:1500]}
"""
    llm = _gemini_turn_answer_eval(prompt, api_key=api_key)
    if llm is None:
        return base
    if not ok:
        llm["is_sufficient"] = False
        if not llm.get("reason"):
            llm["reason"] = reason
    llm["source"] = "rule+gemini"
    result = _ground_turn_eval_fields(llm, allowed, fallback)
    if brief_wiring:
        feedback = result.get("feedback") or ""
        followup = result.get("followup_question") or ""
        if not feedback or len(feedback) > 85 or re.search(r"학생 답변|고 했네요|부족합니다|누락", feedback):
            result["feedback"] = fallback["feedback"]
        if not followup or len(followup) > 58 or followup == question or not re.search(r"핀|단자|전원|신호|어느 부분|어떤 선|어느 선", followup):
            result["followup_question"] = fallback["followup_question"]
    target = _measurement_photo_focus(ana)
    if target and target in (question or "") and not ok and len((answer or "").strip()) < 20 and not any(x in (answer or "") for x in ana.get("equipment", []) if x):
        result["feedback"] = f"{target}에서 무엇을 확인했는지와 그 결과를 판단한 기준을 조금 더 적어 주세요."
        result["followup_question"] = f"{target}에서 확인한 값을 무엇과 비교했나요?"
        result["source"] = "rule+gemini+photo_focus"
    return result


def evaluate_now_what_answer(
    answer: str,
    analysis: dict[str, Any] | None = None,
    question: str = "",
    turn1_answer: str = "",
    *,
    api_key: str | None = None,
    use_llm: bool = True,
) -> dict[str, Any]:
    """Now What 답이 향후 적용·보완 계획을 실제 행동 수준으로 담고 있는지 판정한다."""
    ok, reason, confidence = _rule_now_what_answer_check(answer)
    fallback = _now_what_fallback_support(answer, turn1_answer)
    allowed = _allowed_reflection_blob(
        f"{answer} {turn1_answer}", question, analysis
    )
    ana = analysis if isinstance(analysis, dict) else {}
    base = _turn_eval_payload(
        is_sufficient=ok,
        reason=reason,
        feedback="" if ok else fallback["feedback"],
        example_hint="" if ok else fallback["example_hint"],
        followup_question="" if ok else fallback["followup_question"],
        source="rule",
    )
    if not use_llm:
        return base

    prompt = f"""공업고 전기·전자과 실습 성찰(Now What) 답변을 평가한다.
실습 사진에서 확인된 대상은 {ana.get('image_analysis') or []}이다. 질문에 나온 사진 속 장비가 있으면 피드백과 추가 질문도 그 장비에서 확인한 내용에 집중해라. 학생이 다른 작업을 구체적으로 설명하면 답변을 우선해라.
'좋은 답인가?'처럼 자유롭게 채점하지 마라. 아래 기준만 명시적으로 적용하라.

기준(모두 해당해야 충분):
- 현재 경험과 연결됨
- 향후 적용방법 포함
- 개선/보완계획 포함
- 실제 행동 수준으로 어느 정도 구체적임

부적합 예: "다음에는 잘하겠습니다.", "조심하겠습니다.", "열심히 하겠습니다."
충분 예: "다음에는 예상값을 먼저 정리하고 전원, 입력, 출력 순서로 측정하여 비교하겠다."

규칙:
- 완성 답안을 대신 쓰지 마라.
- 학생 입력에 없는 장비, 수치, 고장 원인을 만들지 마라.
- 불충분하면 학생 답변의 실제 표현을 인용해 부족한 적용 계획만 짚어라.
- '더 열심히' 같은 일반 조언만 반복하지 마라.
- 충분하면 세 필드는 빈 문자열.

JSON만 출력:
{{"is_sufficient": false, "reason": "개선/보완 계획이 추상적임", "feedback": "...", "example_hint": "...", "followup_question": "..."}}

[실습내용]
{(ana.get('raw_input') or '')[:1200]}

[So What 답변]
{(turn1_answer or '')[:800]}

[Now What 질문]
{(question or '')[:500]}

[학생 답변]
{(answer or '')[:1500]}
"""
    llm = _gemini_turn_answer_eval(prompt, api_key=api_key)
    if llm is None:
        return base
    if not ok:
        llm["is_sufficient"] = False
        if not llm.get("reason"):
            llm["reason"] = reason
    llm["source"] = "rule+gemini"
    return _ground_turn_eval_fields(llm, allowed, fallback)


def record_turn_answer_history(
    meta: dict,
    *,
    turn: int,
    answer: str,
    evaluation: dict,
    max_support: int = TURN_SUPPORT_MAX,
) -> dict:
    """Turn 답변·적합성·지원을 누적한다. 기존 단일 필드는 유지하고 revisions 배열을 추가한다."""
    prefix = f"turn{turn}"
    text = (answer or "").strip()
    eval_d = evaluation if isinstance(evaluation, dict) else {}
    if not isinstance(meta, dict):
        meta = {}

    validation = {
        "is_sufficient": bool(eval_d.get("is_sufficient")),
        "reason": str(eval_d.get("reason") or "").strip(),
        "source": str(eval_d.get("source") or "").strip(),
    }
    feedback = str(eval_d.get("feedback") or "").strip()
    example_hint = str(eval_d.get("example_hint") or "").strip()
    followup = str(eval_d.get("followup_question") or "").strip()
    entry = {
        "answer": text,
        "validation": validation,
        "feedback": feedback,
        "example_hint": example_hint,
        "followup_question": followup,
    }
    revisions = meta.get(f"{prefix}_revisions")
    if not isinstance(revisions, list):
        revisions = []
    revisions.append(entry)
    meta[f"{prefix}_revisions"] = revisions

    if not str(meta.get(f"{prefix}_answer_initial") or "").strip():
        meta[f"{prefix}_answer_initial"] = text
    else:
        prev_retry = str(meta.get(f"{prefix}_retry_answer") or "").strip()
        meta[f"{prefix}_retry_answer"] = (
            f"{prev_retry}\n{text}".strip() if prev_retry and prev_retry != text else text
        )
    meta[f"a{turn}"] = text
    meta[f"{prefix}_sufficiency"] = validation
    elements = extract_answer_elements(text)
    if turn == 1:
        meta["turn1_extracted_elements"] = elements
    else:
        meta["turn2_extracted_elements"] = elements
        src = meta.get("turn1_extracted_elements")
        if isinstance(src, dict):
            meta["turn2_source_elements"] = src
    count_key = f"{prefix}_support_count"
    if not eval_d.get("is_sufficient"):
        meta[f"{prefix}_feedback"] = feedback
        meta[f"{prefix}_example_hint"] = example_hint
        meta[f"{prefix}_followup_question"] = followup
        current = int(meta.get(count_key) or 0)
        if current < max_support:
            meta[count_key] = current + 1
    sufficient = bool(eval_d.get("is_sufficient"))
    exhausted = int(meta.get(count_key) or 0) >= max_support
    if sufficient:
        status = "sufficient"
        ready = True
    elif exhausted:
        status = "proceed_with_warning"
        ready = False
    else:
        status = "needs_revision"
        ready = False
    meta[f"{prefix}_proceed_status"] = status
    meta[f"{prefix}_ready"] = ready
    return meta


def can_generate_now_what_question(meta: dict | None) -> bool:
    """So What이 충분하거나, 학생이 명시적으로 진행을 선택한 경우에만 True."""
    m = meta if isinstance(meta, dict) else {}
    if bool((m.get("turn1_sufficiency") or {}).get("is_sufficient")):
        return True
    return bool(m.get("turn1_allow_proceed"))


def can_open_final_reflection(meta: dict | None) -> bool:
    """Now What이 충분하거나, 학생이 명시적으로 진행을 선택한 경우에만 True."""
    if not can_generate_now_what_question(meta):
        return False
    m = meta if isinstance(meta, dict) else {}
    if bool((m.get("turn2_sufficiency") or {}).get("is_sufficient")):
        return True
    return bool(m.get("turn2_allow_proceed"))


def parse_reflection_record(text: str) -> dict[str, Any]:
    """저장된 일지 문자열을 신규/레거시 포맷으로 파싱. 레거시 구간을 신규와 동일 의미로 치환하지 않는다."""
    raw = str(text or "")
    meta: dict[str, Any] = {}
    body = raw
    mi = raw.find(REFLECTION_META_TAG)
    if mi >= 0:
        blob = raw[mi + len(REFLECTION_META_TAG) :].strip()
        body = raw[:mi].rstrip()
        try:
            start = blob.find("{")
            end = blob.rfind("}") + 1
            if start >= 0 and end > start:
                obj = json.loads(blob[start:end])
                if isinstance(obj, dict):
                    meta = obj
        except (ValueError, json.JSONDecodeError, TypeError):
            meta = {}

    def _take(tag: str) -> str:
        i = body.find(tag)
        if i < 0:
            return ""
        segment = body[i + len(tag) :]
        ends = [segment.find(t) for t in _REFLECTION_SECTION_TAGS if t != tag]
        ends = [p for p in ends if p >= 0]
        end = min(ends) if ends else len(segment)
        return segment[:end].strip()

    what = _take("[What]") or _take("[경험]")
    so_what = _take("[So What]") or _take("[의미]")
    now_what = _take("[Now What]") or _take("[적용]")
    legacy_bg = _take("[배경]")
    legacy_sol = _take("[해결]")
    legacy_ref = _take("[성과]")
    fmt = "wswnw" if (what or so_what or now_what) else (
        "legacy_bsr" if (legacy_bg or legacy_sol or legacy_ref) else "plain"
    )
    return {
        "format": fmt,
        "what": what,
        "so_what": so_what,
        "now_what": now_what,
        "legacy_background": legacy_bg,
        "legacy_solution": legacy_sol,
        "legacy_reflection": legacy_ref,
        "meta": meta,
        "raw": raw,
    }


def parse_reflection_log(text: str) -> dict[str, Any]:
    """``parse_reflection_record``의 공개 별칭."""
    return parse_reflection_record(text)


def strip_reflection_meta(text: str) -> str:
    """``[성찰메타]`` JSON 블록을 제거한 문자열."""
    raw = str(text or "")
    i = raw.find(REFLECTION_META_TAG)
    if i < 0:
        return raw.strip()
    return raw[:i].rstrip()


def get_reflection_meta(text: str) -> dict[str, Any]:
    """연구·내부 추적용 메타만 반환. UI/LLM 본문에는 쓰지 않는다."""
    rec = parse_reflection_record(text)
    return dict(rec.get("meta") or {})


def get_reflection_body(text: str) -> str:
    """사용자·포트폴리오·세특·교사의견에 넣을 성찰 본문. 메타 JSON 제외.

    신규는 What/So What/Now What, 레거시는 배경/해결/성과를 그대로 유지한다.
    """
    rec = parse_reflection_record(text)
    if rec["format"] == "wswnw":
        parts: list[str] = []
        if rec.get("what"):
            parts.append(f"[What] {rec['what']}")
        if rec.get("so_what"):
            parts.append(f"[So What] {rec['so_what']}")
        if rec.get("now_what"):
            parts.append(f"[Now What] {rec['now_what']}")
        chk = re.search(r"\[체크리스트:[^\]]*\]", str(text or ""))
        if chk:
            parts.append(chk.group(0))
        return "\n".join(parts).strip()
    if rec["format"] == "legacy_bsr":
        parts = []
        if rec.get("legacy_background"):
            parts.append(f"[배경] {rec['legacy_background']}")
        if rec.get("legacy_solution"):
            parts.append(f"[해결] {rec['legacy_solution']}")
        if rec.get("legacy_reflection"):
            parts.append(f"[성과] {rec['legacy_reflection']}")
        chk = re.search(r"\[체크리스트:[^\]]*\]", str(text or ""))
        if chk:
            parts.append(chk.group(0))
        return "\n".join(parts).strip() if parts else strip_reflection_meta(text)
    return strip_reflection_meta(text)


def reflection_display_sections(text: str) -> list[tuple[str, str, str]]:
    """UI용 (짧은 제목, 설명, 본문) 목록. 레거시 일지는 옛 라벨을 유지한다."""
    rec = parse_reflection_record(text)
    if rec["format"] == "legacy_bsr":
        return [
            ("배경 · 상황", "이전 형식", rec["legacy_background"]),
            ("해결 · 과정", "이전 형식", rec["legacy_solution"]),
            ("성과 · 성찰", "이전 형식", rec["legacy_reflection"]),
        ]
    if rec["format"] == "wswnw":
        return [
            ("What — 실무 경험", "실무 경험", rec["what"]),
            ("So What — 판단 및 성찰", "판단 및 성찰", rec["so_what"]),
            ("Now What — 향후 적용", "향후 적용", rec["now_what"]),
        ]
    body = (text or "").strip()
    return [("실습 기록", "", body)] if body else []


def _portfolio_strip_end(text: str) -> str:
    t = re.sub(r"\s+", " ", (text or "").strip())
    t = re.sub(r"[.。]+$", "", t)
    return t


_PORTFOLIO_END_RE = re.compile(
    r"(했습니다|했어요|하였습니다|했다|하였다|함|입니다)\s*$"
)
_PORTFOLIO_INSTRUMENT_RE = re.compile(
    r"(오실로스코프|멀티미터|로직분석기|스펙트럼분석기|인두|테스터)"
    r"(로|를 활용하여)\s*"
)


def _portfolio_has_batchim(word: str) -> bool:
    if not word:
        return False
    ch = word[-1]
    if "가" <= ch <= "힣":
        return (ord(ch) - ord("가")) % 28 != 0
    return False


def _portfolio_strip_josa(text: str) -> str:
    return re.sub(r"[은는이가을를의]\s*$", "", (text or "").strip())


def _portfolio_ul_lul(noun: str) -> str:
    n = _portfolio_strip_josa(noun)
    if not n:
        return n
    return n + ("을" if _portfolio_has_batchim(n) else "를")


def _portfolio_stem(text: str) -> str:
    t = _portfolio_strip_end(text)
    return _PORTFOLIO_END_RE.sub("", t).rstrip(" ,")


def _portfolio_finish_past(stem: str) -> str:
    t = _portfolio_stem(stem)
    if not t:
        return ""
    if t.endswith("다"):
        return t + "."
    if t.endswith("하였"):
        return t + "다."
    return t + "하였다."


def _portfolio_formalize(text: str, *, future: bool = False) -> str:
    """일지 원문을 직무 포트폴리오 문체로 다듬는다. 사실을 추가하지 않는다."""
    t = _portfolio_stem(text)
    if not t:
        return ""
    t = t.replace("한 뒤,", "한 후 ").replace("한 뒤 ", "한 후 ")
    t = t.replace("한 후,", "한 후 ")
    t = re.sub(r"^(다음에는|다음 실습에서는|다음번에는|다음에도)\s*", "향후에는 ", t)
    t = t.replace("차이가 발생하면", "차이가 발생할 경우")
    if future or re.search(r"(싶다|싶습니다|싶어|하겠다|겠습니다)$", t):
        t = re.sub(r"고 싶습니다$", "고자 한다", t)
        t = re.sub(r"고 싶다$", "고자 한다", t)
        t = re.sub(r"고 싶어$", "고자 한다", t)
        t = re.sub(r"싶습니다$", "하고자 한다", t)
        t = re.sub(r"싶다$", "하고자 한다", t)
        t = re.sub(r"싶어$", "하고자 한다", t)
        t = re.sub(r"(겠습니다|겠다)$", "고자 한다", t)
        if not re.search(r"(한다|하였다|이다)$", t):
            t = t + "다"
        return t + "."
    return _portfolio_finish_past(t)


def _portfolio_extract_action_and_object(what: str) -> tuple[str, str]:
    """What을 수행 행동과 판단 대상으로 나눈다. 없는 목적어는 만들지 않는다."""
    t = _portfolio_stem(what)
    m = re.search(
        r"(.+?)(?:하여|함으로써)\s+(.+?)\s*(확인|판단|점검)$",
        t,
    )
    if m:
        return _portfolio_strip_josa(m.group(1).strip().rstrip(",")), _portfolio_strip_josa(m.group(2).strip())
    return t, ""


def _portfolio_so_what_criterion(so_what: str) -> str:
    """So What에서 판단 기준만 남긴다."""
    s = _portfolio_stem(so_what)
    s = re.sub(r"중점적으로\s*", "", s)
    s = s.replace("예상한 주파수", "예상 주파수")
    s = s.replace("실제 측정된 주파수", "실제 측정 주파수")
    s = s.replace("측정된 주파수", "측정 주파수")
    s = re.sub(r"(확인|판단|점검)$", "", s).rstrip(" ,")
    s = re.sub(r"가 비슷한지$", "를 비교", s)
    s = re.sub(r"이 비슷한지$", "를 비교", s)
    s = re.sub(r"비슷한지$", "를 비교", s)
    return s.strip()


def _portfolio_judgment_object(what: str, so_what: str, extracted: str) -> str:
    """원문에 있는 판단 대상만 고른다."""
    if extracted:
        return _portfolio_strip_josa(extracted)
    blob = f"{what} {so_what}"
    for obj in (
        "회로의 동작 상태",
        "동작 상태",
        "접합 상태",
        "연결 상태",
        "출력 신호의 정상 여부",
        "측정 결과의 차이",
    ):
        if obj in blob:
            return obj
    if "접합" in so_what:
        return "접합 상태"
    if "연결" in blob:
        return "연결 상태"
    return ""


def _portfolio_background(what: str) -> str:
    """목적·맥락 중심. 장비·기판 등 수행 세부은 과정 문장에 맡긴다."""
    t = _portfolio_stem(what)
    if not t:
        return ""
    t = _PORTFOLIO_INSTRUMENT_RE.sub("", t)
    t = re.sub(r"^만능기판에\s*", "", t)
    t = re.sub(r"^브레드보드에\s*", "", t)
    t = re.sub(r"하고,\s*", "하고 ", t)
    if "회로" in t:
        t = re.sub(r"를 조립한 뒤,?\s*", "를 구성하고 ", t)
        t = re.sub(r"를 조립한 후,?\s*", "를 구성하고 ", t)
        t = re.sub(r"를 조립하고,?\s*", "를 구성하고 ", t)
    t = t.replace("한 뒤,", "하고 ").replace("한 뒤 ", "하고 ")
    t = t.replace("한 후,", "하고 ").replace("한 후 ", "하고 ")
    t = re.sub(r"\s+", " ", t).strip(" ,")
    if re.search(r"(확인|판단|점검)$", t):
        t = re.sub(r"(확인|판단|점검)$", r"\1하는 것을 목표로 실습을 수행", t)
    else:
        t = t + "하는 것을 목표로 실습을 수행"
    return _portfolio_finish_past(t)


def _portfolio_process(what: str, so_what: str) -> str:
    """수행 행동 1문장 + 판단 기준 1문장. 목적어 없는 '판단하였다'는 쓰지 않는다."""
    action, extracted_obj = _portfolio_extract_action_and_object(what)
    action = action.replace("한 뒤,", "한 후 ").replace("한 뒤 ", "한 후 ")
    action = action.replace("한 후,", "한 후 ")
    action = re.sub(r"하고,\s*", "하고 ", action)
    action = re.sub(r"를 활용하여\s*", "로 ", action)
    s1 = _portfolio_finish_past(action) if action else _portfolio_formalize(what)

    crit = _portfolio_so_what_criterion(so_what)
    jobj = _portfolio_judgment_object(what, so_what, extracted_obj)
    if not crit:
        return s1 or _portfolio_formalize(what)

    if crit.endswith("비교") and jobj:
        s2 = f"이후 {crit}하여 {_portfolio_ul_lul(jobj)} 판단하였다."
    elif jobj and (_portfolio_strip_josa(jobj) in crit):
        s2 = f"작업 후 {_portfolio_ul_lul(crit)} 확인하였다."
    elif jobj:
        s2 = (
            f"작업 후 {_portfolio_ul_lul(crit)} 확인하여 "
            f"{_portfolio_ul_lul(jobj)} 판단하였다."
        )
    else:
        s2 = f"작업 후 {_portfolio_finish_past(crit + '를 확인')}"
        s2 = s2.replace("를 확인를 확인", "를 확인")
    s2 = re.sub(r"를를 ", "를 ", s2)
    s2 = re.sub(r"을를 ", "을 ", s2)
    s2 = re.sub(r"를을 ", "를 ", s2)
    parts = [p for p in (s1, s2) if p]
    return " ".join(parts)


def _portfolio_future(so_what: str, now_what: str, judgment_obj: str = "") -> str:
    now = _portfolio_formalize(now_what, future=True)
    now = re.sub(r"^향후 ", "향후에는 ", now)
    crit = _portfolio_so_what_criterion(so_what)
    insight = ""
    if so_what and ("비교" in crit or "비슷" in so_what):
        pair = (
            "예상값과 실제 측정값"
            if ("예상" in so_what and "측정" in so_what)
            else crit.replace("를 비교", "").strip()
        )
        obj = _portfolio_strip_josa(judgment_obj)
        if obj.endswith("의 동작 상태"):
            obj = obj[: -len("의 동작 상태")].strip() + " 동작"
        elif obj.endswith("동작 상태"):
            obj = obj[: -len("동작 상태")].strip() + "동작"
        obj = re.sub(r"\s+", " ", obj).strip()
        if pair and obj:
            insight = (
                f"{_portfolio_ul_lul(pair)} 비교하는 과정이 "
                f"{_portfolio_ul_lul(obj)} 판단하는 데 중요함을 확인하였다."
            )
        elif pair:
            insight = f"{_portfolio_ul_lul(pair)} 비교하는 과정의 중요함을 확인하였다."
    elif so_what:
        insight = _portfolio_formalize(so_what)
    if insight and now:
        return f"{insight} {now}"
    return now or insight


def _portfolio_is_troubleshooting(rec: dict[str, Any]) -> bool:
    meta = rec.get("meta") if isinstance(rec.get("meta"), dict) else {}
    if str(meta.get("task_type") or "") == "troubleshooting":
        return True
    if meta.get("problem_occurred"):
        return True
    blob = " ".join(
        str(rec.get(k) or "") for k in ("what", "so_what", "now_what")
    )
    return _text_has_problem(blob)


def _portfolio_ts_background(what: str) -> str:
    """문제 상황 + 진단 목표. 세부 점검 순서는 넣지 않는다."""
    t = _portfolio_stem(what)
    if not t:
        return ""
    t = t.replace("했으나,", "한 후 ").replace("하였으나,", "한 후 ")
    t = t.replace("한 뒤,", "한 후 ").replace("한 뒤 ", "한 후 ")
    parts = re.split(r"\s*(이에|그래서|따라서)\s*", t, maxsplit=1)
    head = re.sub(r"\s+", " ", parts[0]).strip(" .,")
    rest = parts[2].strip(" .,") if len(parts) > 2 else ""
    if not rest:
        m = re.search(
            r"(.+?(?:나오지\s*않(?:았)?다|켜지지\s*않(?:았)?다|동작하지\s*않(?:았)?다))",
            t,
        )
        if m:
            head, rest = re.sub(r"\s+", " ", m.group(1)).strip(" .,"), t[m.end():].strip(" .,")
    head = re.sub(r"나오지\s*않(?:았)?다$", "나타나지 않아", head)
    head = re.sub(r"켜지지\s*않(?:았)?다$", "켜지지 않아", head)
    head = re.sub(r"동작하지\s*않(?:았)?다$", "동작하지 않아", head)
    goals: list[str] = []
    blob = rest or t
    if "연결" in blob or "배선" in blob:
        goals.append("연결 상태")
    if "출력" in blob or "신호" in blob:
        goals.append("출력 신호")
    if goals:
        joined = "와 ".join(goals)
        return (
            f"{head}, 회로의 {joined}를 점검하여 문제 원인을 확인하고자 하였다."
        )
    if "원인" in blob or rest:
        return _portfolio_finish_past(f"{head}, 문제 원인을 확인하고자")
    return _portfolio_finish_past(head)


def _portfolio_ts_process(so_what: str, what: str = "") -> str:
    """점검 순서와 판단 기준만. What의 조립·문제 서술을 다시 쓰지 않는다."""
    raw_sents = [
        x.strip()
        for x in re.split(r"(?<=다)\.\s*", _portfolio_stem(so_what))
        if x.strip()
    ]
    if len(raw_sents) >= 2:
        first = raw_sents[0]
        first = re.sub(
            r"(.+?)이 회로도와 동일하게 연결되어 있는지 확인하는 것을 우선적인 판단 기준으로 삼았다?",
            r"회로도를 기준으로 \1 상태를 우선 확인",
            first,
        )
        first = re.sub(
            r"확인하는 것을 우선적인 판단 기준으로 삼았다?",
            "우선 확인",
            first,
        )
        second = raw_sents[1]
        second = re.sub(r"를 활용하여\s*", "로 ", second)
        second = re.sub(
            r"신호가 정상적으로 전달되는지 확인하는 방식으로 문제 원인을 파악했?",
            "신호 전달 상태를 확인하는 순서로 문제 원인을 단계적으로 점검",
            second,
        )
        second = re.sub(
            r"방식으로 문제 원인을 파악했?",
            "순서로 문제 원인을 단계적으로 점검",
            second,
        )
        return f"{_portfolio_finish_past(first)} {_portfolio_finish_past(second)}"
    s = _portfolio_stem(so_what or what)
    if not s:
        return ""
    s = re.sub(
        r"확인하는 것을 우선적인 판단 기준으로 삼았다?",
        "우선 확인",
        s,
    )
    s = re.sub(r"를 활용하여\s*", "로 ", s)
    return _portfolio_finish_past(s)


def _portfolio_ts_future(so_what: str, now_what: str) -> str:
    """문제 해결 원칙 + 다음 진단 계획. 수행 과정을 다시 길게 쓰지 않는다."""
    blob = f"{so_what} {now_what}"
    bits: list[str] = []
    if "회로도" in blob and "배선" in blob:
        bits.append("회로도를 기준으로 배선 상태를 우선 확인하고")
    elif "배선" in blob:
        bits.append("배선 상태를 우선 확인하고")
    elif "연결" in blob:
        bits.append("연결 상태를 우선 확인하고")
    if "출력" in blob or "신호" in blob or "오실로" in blob:
        bits.append("이후 출력 신호를 단계적으로 측정하는")
    if bits:
        joined = " ".join(bits)
        joined = joined.replace("확인하고 이후", "확인하고, 이후")
        principle = f"문제 발생 시 {joined} 점검 순서가 필요함을 확인하였다."
    else:
        principle = _portfolio_formalize(so_what)
    plan = ""
    if now_what:
        if "단계" in now_what or "순서" in now_what:
            plan = (
                "향후 유사한 문제가 발생하면 동일한 순서로 점검하여 "
                "문제 위치를 보다 체계적으로 찾아가고자 한다."
            )
        else:
            plan = _portfolio_formalize(now_what, future=True)
            plan = re.sub(r"^향후에는\s*", "향후 ", plan)
    if principle and plan:
        return f"{principle} {plan}"
    return plan or principle


def generate_portfolio_entry(bsr_text: str) -> dict[str, Any]:
    """What–So What–Now What(또는 레거시 BSR)을 포트폴리오 출력용 섹션으로 재구성.

    저장 원문은 변경하지 않는다. LLM을 호출하지 않아 미리보기마다 문장이 달라지지 않는다.
    """
    rec = parse_reflection_record(bsr_text)
    fmt = rec.get("format") or "plain"
    if fmt == "legacy_bsr":
        return {
            "format": "legacy_bsr",
            "sections": [
                ("이전 형식 · 실습 배경 및 목표", rec.get("legacy_background") or ""),
                ("이전 형식 · 수행 과정", rec.get("legacy_solution") or ""),
                ("이전 형식 · 성과 및 성찰", rec.get("legacy_reflection") or ""),
            ],
            "chips": [],
        }
    if fmt == "wswnw":
        what = rec.get("what") or ""
        so_what = rec.get("so_what") or ""
        now_what = rec.get("now_what") or ""
        if _portfolio_is_troubleshooting(rec):
            background = _portfolio_ts_background(what)
            process = _portfolio_ts_process(so_what, what)
            future = _portfolio_ts_future(so_what, now_what)
        else:
            _action, extracted_obj = _portfolio_extract_action_and_object(what)
            jobj = _portfolio_judgment_object(what, so_what, extracted_obj)
            background = _portfolio_background(what)
            process = _portfolio_process(what, so_what)
            future = _portfolio_future(so_what, now_what, jobj)
        return {
            "format": "wswnw",
            "sections": [
                ("실습 배경 및 목표", background),
                ("수행 과정 및 핵심 판단", process),
                ("성찰 및 향후 적용", future),
            ],
            "chips": _portfolio_fact_chips(rec),
        }
    body = get_reflection_body(bsr_text)
    return {
        "format": "plain",
        "sections": [("실습 기록", body)] if body else [],
        "chips": [],
    }


def _portfolio_fact_chips(rec: dict[str, Any]) -> list[str]:
    """원문에 실제로 등장하는 작업·장비만 짧은 태그로 만든다."""
    meta = rec.get("meta") if isinstance(rec.get("meta"), dict) else {}
    memo = str(meta.get("raw_input") or "")
    eq = meta.get("equipment") or []
    eq_txt = " ".join(str(x) for x in eq) if isinstance(eq, list) else str(eq)
    blob = " ".join(
        [
            rec.get("what") or "",
            rec.get("so_what") or "",
            rec.get("now_what") or "",
            memo,
            eq_txt,
        ]
    )
    chips: list[str] = []

    def _add(label: str, *needles: str) -> None:
        if label in chips:
            return
        if all(n in blob for n in needles):
            chips.append(label)

    _add("7세그먼트 회로 조립", "7세그먼트", "조립")
    _add("오실로스코프 계측", "오실로스코프")
    _add("주파수 측정", "주파수")
    if "주파수 측정" not in chips:
        _add("전압 측정", "전압")
        _add("전류 측정", "전류")
    _add("멀티미터 계측", "멀티미터")
    _add("납땜", "납땜")
    _add("아두이노", "아두이노")
    _add("PLC", "PLC")
    return chips[:4]


def render_portfolio_entry_html(bsr_text: str, highlight_terms: bool = True) -> str:
    """포트폴리오 미리보기·HTML·PDF용. 신규/레거시 라벨을 구분한다."""
    entry = generate_portfolio_entry(bsr_text)
    escaped = lambda s: (s or "").replace("<", "&lt;").replace(">", "&gt;")
    ncs_terms = _get_ncs_terms() if highlight_terms else set()
    accents = ("#1d4ed8", "#b45309", "#047857", "#475569")

    def _title_style(accent: str) -> str:
        return (
            "display:block;"
            "font-family:'Noto Sans KR','Segoe UI',sans-serif;"
            f"color:{accent};"
            "font-size:1.02em;font-weight:700;letter-spacing:-0.01em;"
            "margin:1.05rem 0 0.5rem 0;"
            "padding:0.2rem 0 0.45rem 0.75rem;"
            f"border-left:3px solid {accent};"
            f"border-bottom:1px solid {accent}26;"
            "background:transparent;"
        )

    body_style = (
        "padding:0.15rem 0 0.35rem 0.95rem;"
        "color:#334155;line-height:1.8;font-size:0.95em;word-wrap:break-word;"
        "border-left:2px solid #f1f5f9;margin:0 0 0.9rem 0.15em;"
    )
    empty_placeholder = (
        "<span style=\"color:#94a3b8;font-style:italic;font-size:0.9em;\">"
        "(내용 없음)</span>"
    )
    parts: list[str] = []
    for i, (label, content) in enumerate(entry.get("sections") or []):
        if not (content or "").strip() and not label:
            continue
        accent = accents[i % len(accents)]
        cnt = content.strip()
        if ncs_terms and cnt:
            cnt = _highlight_ncs_terms(cnt, ncs_terms)
        else:
            cnt = escaped(cnt)
        if not (cnt or "").strip():
            cnt = empty_placeholder
        parts.append(
            "<section style='display:block;margin:0 0 0.35rem 0;'>"
            f"<h4 style='{_title_style(accent)}'>{escaped(label)}</h4>"
            f"<div style='{body_style}'>{cnt}</div>"
            "</section>"
        )
    chk = re.search(r"\[체크리스트:[^\]]*\]", str(bsr_text or ""))
    if chk:
        parts.append(render_bsr_highlighted(chk.group(0), highlight_terms=highlight_terms))
    return (
        "<div class='bsr-report' style=\"line-height:1.75;color:#1e293b;\">"
        + "".join(parts).replace("\n", "<br/>")
        + "</div>"
    )


def build_reflection_string(
    what: str,
    so_what: str,
    now_what: str,
    *,
    meta: dict | None = None,
    checked_items: list[str] | None = None,
) -> str:
    parts = [
        f"[What] {(what or '').strip()}",
        f"[So What] {(so_what or '').strip()}",
        f"[Now What] {(now_what or '').strip()}",
    ]
    if checked_items:
        parts.append(f"[체크리스트: {'; '.join(checked_items)}]")
    if meta:
        compact = {
            k: meta.get(k)
            for k in (
                "task_type",
                "problem_occurred",
                "task",
                "equipment",
                "ncs_unit",
                "input_validation",
                "analysis_mode",
                "turn1_focus",
                "turn1_extracted_elements",
                "turn1_proceed_status",
                "turn1_question",
                "turn1_answer",
                "turn1_answer_initial",
                "turn1_sufficiency",
                "turn1_feedback",
                "turn1_example_hint",
                "turn1_followup_question",
                "turn1_retry_answer",
                "turn1_revisions",
                "turn1_support_count",
                "turn2_source_elements",
                "turn2_extracted_elements",
                "turn2_proceed_status",
                "turn2_question",
                "turn2_answer",
                "turn2_answer_initial",
                "turn2_sufficiency",
                "turn2_feedback",
                "turn2_example_hint",
                "turn2_followup_question",
                "turn2_retry_answer",
                "turn2_revisions",
                "turn2_support_count",
                "raw_input",
                "photo_relevance",
                "reflection_focus",
                "evidence",
                "image_analysis",
            )
            if meta.get(k) not in (None, "", [])
        }
        try:
            parts.append(REFLECTION_META_TAG + json.dumps(compact, ensure_ascii=False))
        except (TypeError, ValueError):
            pass
    return "\n".join(parts)


def _parse_analysis_json(raw: str) -> dict[str, Any] | None:
    if not (raw or "").strip():
        return None
    t = raw.strip()
    t = re.sub(r"^```(?:json)?\s*", "", t, flags=re.IGNORECASE)
    t = re.sub(r"\s*```\s*$", "", t)
    try:
        start = t.index("{")
        end = t.rindex("}") + 1
        obj = json.loads(t[start:end])
    except (ValueError, json.JSONDecodeError, KeyError):
        return None
    if not isinstance(obj, dict):
        return None
    return obj


def _grounded_equipment(candidates: list, memo: str, detected: list | None) -> list[str]:
    allowed = set(_equipment_from_inputs(memo, detected))
    blob = (memo or "").lower()
    out: list[str] = []
    for c in candidates or []:
        name = str(c or "").strip()
        if not name:
            continue
        if name in allowed or name.lower() in blob or name in (memo or ""):
            if name not in out:
                out.append(name)
    return out[:8]


def merge_practice_analysis(heuristic: dict[str, Any], model: dict | None) -> dict[str, Any]:
    """우선순위: 학생 원문 > 고신뢰 사진 장비 > 휴리스틱 > LLM.

    LLM이 troubleshooting을 넣어도 원문에 문제 서술이 없으면 채택하지 않는다.
    LLM 장비는 원문 또는 이미 허용된 장비 목록에 있을 때만 남긴다.
    """
    out = dict(heuristic)
    if not model:
        return out
    memo = str(heuristic.get("raw_input") or "")
    detected = heuristic.get("image_analysis") or heuristic.get("equipment")
    # 문제 발생 여부는 학생 텍스트만 따른다.
    out["problem_occurred"] = bool(heuristic.get("problem_occurred"))
    if out["problem_occurred"]:
        out["task_type"] = "troubleshooting"
    else:
        m_type = str(model.get("task_type") or "").strip()
        h_type = str(heuristic.get("task_type") or "general")
        if m_type == "troubleshooting":
            pass
        elif h_type != "general":
            out["task_type"] = h_type
        else:
            # 원문에 유형 키워드가 없으면 LLM이 assembly/measurement 등으로 올리지 않는다.
            out["task_type"] = "general"
    eq = _grounded_equipment(model.get("equipment") or [], memo, detected)
    if eq:
        # 휴리스틱(원문+고신뢰 사진) 목록을 우선하고, 그 안에서만 보강
        base = list(heuristic.get("equipment") or [])
        merged_eq: list[str] = []
        for n in base + eq:
            if n and n not in merged_eq:
                merged_eq.append(n)
        out["equipment"] = merged_eq[:8]
    task = str(model.get("task") or "").strip()
    if task and (task[:12] in memo or any(w and w in memo for w in re.findall(r"[가-힣A-Za-z0-9]{2,}", task)[:6])):
        out["task"] = task[:120]
    ncs = str(model.get("ncs_unit") or "").strip()
    if ncs and not out.get("ncs_unit"):
        out["ncs_unit"] = ncs
    return out


def analyze_practice_experience(
    memo: str,
    detected_tools: list | None = None,
    ncs_unit: str = "",
    *,
    api_key: str | None = None,
) -> dict[str, Any]:
    """사진·메모에서 구조화 JSON을 만든다. 실패 시 휴리스틱만 반환."""
    heur = heuristic_practice_analysis(memo, detected_tools, ncs_unit)
    key = resolve_google_api_key(api_key)
    if not key or not (memo or "").strip():
        return heur
    tools = _detected_tools_to_str(detected_tools)
    prompt = f"""공업고 전자 실습 일지를 분석한다. 학생 입력에 없는 사실·장비·문제를 만들지 마라.
출력은 JSON 하나만. 키:
task_type (troubleshooting|measurement|assembly|design|embedded_programming|general),
problem_occurred (boolean, 동작하지 않음·나오지 않음·켜지지 않음·오류·원인 확인 등 이상 증상이 명시된 경우만 true. 오실로스코프·측정만 있으면 false),
task, equipment (배열, 입력/사진에 있는 것만), ncs_unit, evidence, reflection_focus.
problem_occurred가 true이면 task_type은 반드시 troubleshooting이다. 측정 장비를 썼어도 문제 진단이 핵심이면 troubleshooting이다.

[학생 메모]
{(memo or '')[:2000]}

[사진 인식]
{tools}

[NCS]
{ncs_unit or '미정'}
"""
    try:
        import google.generativeai as genai

        genai.configure(api_key=key)
        raw = gemini_generate_text(
            genai,
            prompt,
            generation_config={
                "temperature": 0.1,
                "max_output_tokens": 1024,
                "response_mime_type": "application/json",
            },
        )
        parsed = _parse_analysis_json(raw or "")
        if parsed is None:
            raw2 = gemini_generate_text(
                genai,
                prompt,
                generation_config={"temperature": 0.1, "max_output_tokens": 1024},
            )
            parsed = _parse_analysis_json(raw2 or "")
        merged = merge_practice_analysis(heur, parsed)
        merged["image_analysis"] = heur["image_analysis"]
        return merged
    except Exception:
        return heur


def _troubleshoot_symptom_lead(memo: str) -> str:
    t = memo or ""
    if re.search(r"표시가\s*나오지\s*않|원하는\s*표시|표시되지\s*않", t):
        return "원하는 표시가 나오지 않았을 때"
    if re.search(r"켜지지\s*않|안\s*켜", t):
        return "회로가 켜지지 않았을 때"
    if re.search(r"동작하지\s*않", t):
        return "회로가 정상적으로 동작하지 않았을 때"
    if re.search(r"신호가\s*나오지\s*않|신호가\s*없", t):
        return "신호가 나오지 않았을 때"
    return "문제가 발생했을 때"


def _troubleshoot_check_targets(memo: str) -> str:
    t = memo or ""
    parts: list[str] = []
    if "배선" in t and re.search(r"IC|아이씨", t, re.I):
        parts.append("배선과 IC 연결 상태")
    elif "배선" in t:
        parts.append("배선")
    elif re.search(r"연결\s*상태|연결 부분", t):
        parts.append("연결 상태")
    if "납땜" in t:
        parts.append("납땜 상태")
    if not parts:
        return ""
    return "와 ".join(dict.fromkeys(parts))


def fallback_so_what_question(analysis: dict[str, Any]) -> str:
    memo = str(analysis.get("raw_input") or "").strip()
    task = (analysis.get("task") or "").strip() or memo or "오늘 작업"
    eq = analysis.get("equipment") or []
    eq_s = eq[0] if eq else ""
    t = analysis.get("task_type") or "general"
    vague = t == "general" or len(memo) < 18
    if t == "troubleshooting" or analysis.get("problem_occurred"):
        lead = _troubleshoot_symptom_lead(memo)
        targets = _troubleshoot_check_targets(memo)
        if targets:
            return (
                f"{lead} {targets} 중 어떤 부분을 먼저 확인했고, "
                "그 부분부터 점검한 이유는 무엇인가요?"
            )
        return (
            f"{lead} 원인을 찾기 위해 어떤 부분을 먼저 확인했고, "
            "왜 그 부분부터 점검했나요?"
        )
    if t == "measurement":
        if eq_s:
            return (
                f"{eq_s}로 측정하면서 정상 여부를 확인하기 위해 "
                "어떤 값을 중점적으로 확인했나요?"
            )
        return "출력 파형을 측정하면서 정상 여부를 확인하기 위해 어떤 값을 중점적으로 확인했나요?"
    if t == "assembly":
        named: list[str] = []
        if "저항" in memo:
            named.append("저항")
        if re.search(r"LED|led|엘이디", memo, re.I):
            named.append("LED")
        subject = "과 ".join(named) if named else (eq_s or "부품")
        return f"{subject}를 납땜할 때 접합 상태가 적절한지 어떤 부분을 확인했나요?"
    if t == "design":
        return "저항값을 변경할 때 어떤 조건을 기준으로 새로운 값을 선택했나요?"
    if t == "embedded_programming":
        return "프로그램이 의도한 대로 동작하는지 어떤 방법으로 직접 확인했나요?"
    if "정리" in memo:
        work = "재료 정리" if "재료" in memo else (task if task != "오늘 작업" else "정리")
        return f"{work} 작업에서 어떤 정보를 보고 같은 종류라고 판단해 정리했나요?"
    if vague:
        return "오늘 수행한 작업에서 결과를 확인하기 위해 실제로 어떤 과정을 거쳤나요?"
    return f"오늘 수행한 {task}에서 결과를 확인하기 위해 실제로 어떤 과정을 거쳤나요?"


def _clause_from_turn1_answer(answer1: str, *, max_len: int = 72) -> str:
    """Turn 1 답변의 핵심을 잘리지 않은 짧은 절로 정리. 따옴표 인용·말줄임은 쓰지 않는다."""
    a = re.sub(r"\s+", " ", (answer1 or "").strip())
    a = re.sub(r"[.。!?？]+$", "", a)
    if "…" in a or "..." in a:
        return ""
    # 시연에서 자주 나오는 확인 행동만, 학생이 말한 어휘 범위에서 자연스럽게 다시 말한다.
    if "주파수" in a and ("측정" in a or "비슷" in a or "비교" in a):
        return "예상 주파수와 실제 측정 주파수를 비교해 확인했"
    if "전압" in a and ("측정" in a or "확인" in a or "비교" in a):
        return "측정한 전압으로 상태를 확인했"
    if "전류" in a and ("측정" in a or "확인" in a or "비교" in a):
        return "측정한 전류로 상태를 확인했"
    a = re.sub(r"(습니다|어요|했어요|였습니다|하였습니다)$", "", a)
    if len(a) < 8 or len(a) > max_len:
        return ""
    return a


def _practice_context_blob(analysis: dict[str, Any] | None) -> str:
    """What·사진 분석·NCS·작업 유형만 묶는다. So What 답변 단어는 넣지 않는다."""
    ana = analysis or {}
    parts = [
        str(ana.get("raw_input") or ""),
        str(ana.get("task") or ""),
        str(ana.get("ncs_unit") or ""),
        str(ana.get("task_type") or ""),
    ]
    for key in ("equipment", "image_analysis"):
        val = ana.get(key)
        if isinstance(val, list):
            parts.extend(str(x) for x in val if str(x).strip())
        elif val:
            parts.append(str(val))
    return " ".join(parts)


def _practice_is_organizing(blob: str) -> bool:
    """실습 원문이 재료·부품 정리인 경우에만 True. 조립·측정 중 단어 하나는 해당하지 않는다."""
    text = blob or ""
    if any(k in text for k in ("조립", "납땜", "솔더", "기판", "배선", "측정", "회로", "모터")):
        return False
    return any(k in text for k in ("정리", "분류", "재료"))


_NOW_WHAT_JOB_ANCHORS = (
    "조립", "납땜", "솔더", "회로", "기판", "배선", "측정", "설계",
    "코딩", "프로그램", "디버깅", "정리", "분류", "재료", "모터", "세그먼트", "저항",
)


def _loose_content_tokens(text: str) -> set[str]:
    """조사·어미를 걷어 성찰 표현이 질문에 녹아 있는지만 본다."""
    stop = _CONTENT_STOP | {
        "확인", "비교", "점검", "판단", "기준", "부분", "방법", "상태", "다음", "적용",
    }
    suffixes = (
        "했습니다", "했어요", "했는지", "합니다", "인지", "에서", "으로",
        "되어", "하고", "으며", "거나", "는지", "은지", "았는지",
        "을", "를", "은", "는", "이", "가", "의", "와", "과", "도", "로",
    )
    out: set[str] = set()
    for token in _content_tokens(text):
        cur = token
        for _ in range(3):
            trimmed = False
            for suf in suffixes:
                if cur.endswith(suf) and len(cur) - len(suf) >= 2:
                    cur = cur[: -len(suf)]
                    trimmed = True
                    break
            if not trimmed:
                break
        if len(cur) >= 2 and cur not in stop:
            out.add(cur)
    return out


def _now_what_same_job(question: str, practice_blob: str) -> bool:
    anchors = [a for a in _NOW_WHAT_JOB_ANCHORS if a in (practice_blob or "")]
    if not anchors:
        return True
    return any(a in (question or "") for a in anchors)


def _now_what_links_reflection(question: str, answer1: str) -> bool:
    """So What 답의 판단·확인 내용이 질문에 남아 있는지. 짧은 답은 통과."""
    answer = (answer1 or "").strip()
    if len(answer) < 12:
        return True
    tokens = _loose_content_tokens(answer)
    if not tokens:
        return True
    q = question or ""
    return any(token in q for token in tokens)


def _now_what_invents_experience(question: str, practice_blob: str) -> bool:
    """학생이 하지 않은 정리·분류 활동을 So What 단어 하나로 만들어 내는지."""
    if _practice_is_organizing(practice_blob):
        return False
    q = question or ""
    if re.search(r"재료를\s*정리|비슷한\s*재료|더\s*쉽게\s*찾|기준으로\s*정리", q):
        return True
    if "정리" in q and "정리" not in (practice_blob or "") and "분류" not in (practice_blob or ""):
        return True
    return False


def _now_what_check_failures(
    question: str,
    analysis: dict[str, Any],
    answer1: str,
) -> list[str]:
    """Now What 채택 전 네 가지. 하나라도 실패하면 다시 생성한다."""
    blob = _practice_context_blob(analysis)
    q = question or ""
    failed: list[str] = []
    if not _now_what_same_job(q, blob):
        failed.append("원래 실습내용과 동일한 직무·작업 맥락이 아님")
    if not _now_what_links_reflection(q, answer1):
        failed.append("So What에서 성찰한 판단이나 기준과 연결되지 않음")
    if not _FUTURE_NOW_WHAT_RE.search(q):
        failed.append("다음 유사 실무상황에서의 적용·개선 행동을 묻지 않음")
    if _now_what_invents_experience(q, blob):
        failed.append("학생이 하지 않은 새로운 경험을 만들어냄")
    return failed


def _assembly_now_what_from_reflection(answer1: str, practice_blob: str) -> str:
    """조립 성찰에서 학생이 말한 확인 항목만 다음 조립의 적용·개선으로 묻는다."""
    answer = answer1 or ""
    themes: list[str] = []
    for label, keys in (
        ("부품 위치", ("위치",)),
        ("연결 방향", ("방향",)),
        ("기판 밀착", ("밀착",)),
        ("납땜", ("납땜", "솔더")),
        ("배선", ("배선",)),
        ("동작", ("동작",)),
    ):
        if any(k in answer for k in keys):
            themes.append(label)
    if not themes:
        return ""
    named = ", ".join(themes[:3])
    if not named.endswith("상태"):
        named += " 상태"
    work = "회로 조립" if "회로" in (practice_blob or "") else "조립"
    return (
        f"이번에 확인했던 {named}를 다음 {work}에서는 "
        "어떻게 적용하거나 개선하겠나요?"
    )


def fallback_now_what_question(analysis: dict[str, Any], answer1: str) -> str:
    """Turn 2 fallback. 학생 답변을 잘라 따옴표로 붙이지 않는다."""
    t = analysis.get("task_type") or "general"
    a1 = answer1 or ""
    practice_blob = _practice_context_blob(analysis)
    safe = (
        "방금 설명한 확인 방법을 다음 실습에서 더 효과적으로 적용하기 위해 "
        "어떤 점을 보완하고 싶나요?"
    )
    if t == "troubleshooting":
        if "배선" in a1 and "측정" in a1:
            return (
                "이번에는 배선을 먼저 확인한 뒤 출력 신호를 측정했는데, "
                "다음에 비슷한 문제가 발생한다면 더 빠르게 원인을 찾기 위해 "
                "점검 순서를 어떻게 정하고 싶나요?"
            )
        if "납땜" in a1 or "연결" in a1:
            return (
                "이번처럼 연결 상태를 확인하는 방식으로 원인을 좁혔는데, "
                "다음에 비슷한 문제가 발생한다면 점검 순서를 어떻게 정하고 싶나요?"
            )
        return (
            "다음에 비슷한 문제가 발생한다면 원인을 더 체계적으로 찾기 위해 "
            "점검 순서를 어떻게 정하고 싶나요?"
        )
    if _practice_is_organizing(practice_blob):
        elems = extract_answer_elements(answer1)
        crit = str(elems.get("criterion") or "").strip()
        # '표시된 위치'의 '표시'처럼 단어 하나만으로 정리 작업이라고 단정하지 않는다.
        if crit and crit not in {"표시", "판단 기준"}:
            return (
                f"앞에서 {crit}를 기준으로 정리했다고 했어요. "
                "다음에 비슷한 재료를 정리한다면, "
                "필요한 부품을 더 쉽게 찾을 수 있도록 어떤 순서나 방식으로 배치하면 좋을까요?"
            )
    if t == "assembly" or any(k in practice_blob for k in ("조립", "납땜", "기판")):
        themed = _assembly_now_what_from_reflection(a1, practice_blob)
        if themed:
            return themed
    clause = _clause_from_turn1_answer(answer1)
    if not clause:
        if t == "measurement":
            return (
                "방금 설명한 확인 방법을 다음 측정에서 더 정확하게 적용하기 위해 "
                "어떤 점을 보완하고 싶나요?"
            )
        if t == "assembly":
            return (
                "방금 설명한 확인 방법을 다음 조립에서 더 안정적으로 적용하려면 "
                "작업 과정에서 어떤 점을 확인하고 싶나요?"
            )
        return safe
    if clause.endswith(("는데", "해서")):
        lead = clause
    elif clause.endswith("했"):
        lead = clause + "는데"
    else:
        lead = clause + "는데"
    if t == "measurement":
        return (
            f"{lead}, 다음 측정에서는 이 방법을 더 정확하게 적용하기 위해 "
            "어떤 점을 보완하고 싶나요?"
        )
    if t == "assembly":
        return (
            f"{lead}, 다음 조립에서 이 방법을 더 안정적으로 적용하려면 "
            "어떤 점을 확인하고 싶나요?"
        )
    if t == "design":
        return (
            f"{lead}, 다음 설계에 이 판단을 적용한다면 "
            "값 선정이나 검증을 어떤 순서로 하고 싶나요?"
        )
    if t == "embedded_programming":
        return (
            f"{lead}, 다음 코딩·디버깅에서는 "
            "어떤 테스트를 더 일찍 넣고 싶나요?"
        )
    return (
        f"{lead}, 다음 실습에서 이 방법을 더 효과적으로 적용하기 위해 "
        "어떤 점을 보완하거나 확인하고 싶나요?"
    )


_INVENTED_FACT_MARKERS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("오실로스코프", ("오실로", "oscillo", "파형")),
    ("멀티미터", ("멀티미터", "테스터", "multimeter")),
    ("납땜", ("납땜", "솔더", "solder")),
    ("아두이노", ("아두이노", "arduino", "mcu")),
    ("PCB", ("pcb", "스키매틱")),
    ("브레드보드", ("브레드", "breadboard")),
    ("인두", ("인두", "납땜기")),
)


def _question_invents_unknown_equipment(question: str, analysis: dict[str, Any]) -> bool:
    q = question or ""
    memo = str(analysis.get("raw_input") or "")
    ans = str(analysis.get("_turn1_answer") or "")
    known = " ".join(str(x) for x in (analysis.get("equipment") or [])) + " " + memo + " " + ans
    if "기판" in known:
        known += " PCB pcb"
    if "테스터" in known:
        known += " 멀티미터"
    known_l = known.lower()
    for eq in _KNOWN_EQUIPMENT:
        if eq in q and eq not in known and eq.lower() not in known_l:
            return True
    for _label, markers in _INVENTED_FACT_MARKERS:
        if any(m.lower() in q.lower() or m in q for m in markers):
            if not any(m.lower() in known_l or m in known for m in markers):
                return True
    if not analysis.get("problem_occurred"):
        if re.search(r"켜지지\s*않|고장|오류 원인|불량의 원인|오동작", q):
            return True
    for qty in ("전압", "전류", "주파수", "진폭"):
        if qty in q and qty not in known:
            return True
    for jargon in _UNGROUNDED_JARGON:
        if jargon.lower() in q.lower() and jargon.lower() not in known_l and jargon not in known:
            return True
    return False


_UNGROUNDED_JARGON = (
    "Time/Div", "Volt/Div", "V/div", "T/div", "트리거 레벨", "프로브 보정",
    "로직분석기", "스펙트럼", "FFT", "진폭", "왜곡", "오버슈트", "듀티비",
    "안정성", "노이즈", "오차", "불량률", "신뢰성", "리플",
)
_TURN2_FORBIDDEN_UNLESS_SAID = (
    "안정성", "왜곡", "진폭", "Time/Div", "Volt/Div", "V/div", "노이즈",
    "오차", "불량률", "오버슈트", "듀티", "트리거", "프로브 보정",
    "신뢰성", "리플", "정확도 저하",
)

_ABSTRACT_SO_WHAT_RE = re.compile(
    r"무엇을 배웠|어떻게 느꼈|무엇이 중요했|느낀 점은|배운 점은\s*무엇|"
    r"어떤 점을?\s*가장\s*중요|중요하게\s*생각|무엇이 중요하다고 생각"
)
_HYPOTHETICAL_SO_WHAT_RE = re.compile(
    r"판단할 수 있|확인할 수 있|알 수 있|일반적으로 어떤 방법|"
    r"어떤 방법이 있|어떻게 하면 되|이론상"
)
_FUTURE_NOW_WHAT_RE = re.compile(
    r"다음|향후|다음번|적용|보완|예방|개선|바꾸고|확인하고 싶|하고 싶"
)
_CONTENT_STOP = {
    "그리고", "그래서", "그러나", "이번", "오늘", "실습", "작업", "확인", "했습니다",
    "했어요", "생각", "것", "수", "때", "더", "가장", "부분", "위해", "하는",
}


def _content_tokens(text: str) -> set[str]:
    toks = set(re.findall(r"[가-힣A-Za-z0-9]{2,}", text or ""))
    return {t for t in toks if t not in _CONTENT_STOP and len(t) >= 2}


def _so_what_question_ok(q: str, analysis: dict[str, Any]) -> bool:
    if not q or ("?" not in q and "？" not in q):
        return False
    if _ABSTRACT_SO_WHAT_RE.search(q):
        return False
    if _HYPOTHETICAL_SO_WHAT_RE.search(q):
        return False
    if _question_invents_unknown_equipment(q, analysis):
        return False
    if not analysis.get("problem_occurred"):
        if re.search(r"켜지지\s*않|고장|오류 원인|불량의 원인", q):
            return False
    if str(analysis.get("task_type") or "") == "troubleshooting" or analysis.get("problem_occurred"):
        if re.search(r"어떤\s*값|중점적으로\s*확인했|측정하면서\s*정상", q):
            if not re.search(r"먼저|순서|원인|점검한 이유|왜\s*그", q):
                return False
        if not re.search(r"먼저|순서|원인|점검|왜 |어떤 부분|어느 부분|어디부터", q):
            return False
    return True


def _now_what_adds_unsaid_concepts(q: str, answer1: str, memo: str) -> bool:
    known = f"{answer1 or ''} {memo or ''}"
    known_l = known.lower()
    for concept in _TURN2_FORBIDDEN_UNLESS_SAID:
        if concept.lower() in (q or "").lower() and concept.lower() not in known_l and concept not in known:
            return True
    if re.search(r"불량", q or "") and "불량" not in known:
        return True
    return False


def _looks_like_truncated_quote(q: str) -> bool:
    """잘린 학생 답변을 따옴표로 붙인 질문(‘…확인했습...’을)을 거른다."""
    text = q or ""
    if re.search(r"[‘'\"].{6,}(?:…|\.{2,3}|⋯)[’'\"]\s*(을|를|이라는|라는|으로)", text):
        return True
    if re.search(r"[‘'][^‘']{10,}[’']을", text) and ("…" in text or "..." in text or "⋯" in text):
        return True
    if re.search(r"(습|했습|합니)(?:…|\.{2,3}|⋯)", text):
        return True
    if re.search(r"(?:…|\.{2,3}|⋯)[’'\"]?\s*(을|를)\s*다음", text):
        return True
    return False


_OFFTASK_NOW_WHAT_RE = re.compile(
    r"기준으로\s*정리|비슷한\s*재료|재료를\s*정리|더\s*쉽게\s*찾"
)


def _finalize_now_what_question(
    question: str,
    analysis: dict[str, Any],
    answer1: str,
) -> str:
    """채택 직전 마지막 관문. 실습과 다른 정리 질문이면 같은 작업의 적용 질문으로 바꾼다."""
    blob = _practice_context_blob(analysis)
    text = (question or "").strip()
    off_task = bool(_OFFTASK_NOW_WHAT_RE.search(text)) and not _practice_is_organizing(blob)
    if text and not off_task and _now_what_question_ok(text, analysis, answer1):
        return text
    if any(k in blob for k in ("조립", "납땜", "기판", "회로")) or str(analysis.get("task_type") or "") == "assembly":
        themed = _assembly_now_what_from_reflection(answer1, blob)
        if themed and not _OFFTASK_NOW_WHAT_RE.search(themed):
            return themed
        return (
            "이번에 확인했던 부품 위치, 연결 방향, 납땜 상태를 "
            "다음 회로 조립에서는 어떻게 적용하거나 개선하겠나요?"
        )
    if "측정" in blob or str(analysis.get("task_type") or "") == "measurement":
        return "이번에 확인했던 방법을 다음 측정에서는 어떻게 적용하거나 개선하겠나요?"
    if str(analysis.get("task_type") or "") == "troubleshooting" or analysis.get("problem_occurred"):
        return (
            "다음에 비슷한 문제가 발생한다면 원인을 더 체계적으로 찾기 위해 "
            "점검 순서를 어떻게 정하고 싶나요?"
        )
    return (
        "이번에 확인했던 방법을 다음에도 비슷한 작업을 할 때 "
        "어떻게 적용하거나 개선하겠나요?"
    )


def _now_what_question_ok(q: str, analysis: dict[str, Any], answer1: str) -> bool:
    if not q or ("?" not in q and "？" not in q):
        return False
    if _looks_like_truncated_quote(q):
        return False
    if _question_invents_unknown_equipment(q, {**analysis, "_turn1_answer": answer1}):
        return False
    if _now_what_adds_unsaid_concepts(q, answer1, str(analysis.get("raw_input") or "")):
        return False
    if _now_what_check_failures(q, analysis, answer1):
        return False
    if str(analysis.get("task_type") or "") == "troubleshooting":
        if not re.search(r"순서|원인|문제|점검|진단", q):
            return False
    return True


def _measurement_photo_focus(analysis):
    items = analysis.get("image_analysis") or []
    memo = str(analysis.get("raw_input") or "")
    if analysis.get("task_type") == "measurement" and len(items) == 1:
        name = str(items[0])
        if name in memo and name in ("전원공급기", "전원공급장치", "오실로스코프", "멀티미터", "함수발생기"):
            return name
    return ""


def generate_so_what_question(analysis: dict[str, Any], *, api_key: str | None = None) -> str:
    """Turn 1: So What? — 판단·기준·방법을 하나만 묻는다."""
    wiring = _wiring_focus(analysis) and not analysis.get("problem_occurred")
    fb = "배선이 회로도와 일치하는지 어떻게 확인했나요?" if wiring else fallback_so_what_question(analysis)
    key = resolve_google_api_key(api_key)
    if not key:
        return fb
    focus = resolve_so_what_focus(analysis)
    payload = json.dumps(
        {
            "task_type": analysis.get("task_type"),
            "problem_occurred": analysis.get("problem_occurred"),
            "task": analysis.get("task"),
            "equipment": analysis.get("equipment"),
            "raw_input": analysis.get("raw_input"),
            "image_analysis": analysis.get("image_analysis"),
            "question_focus": focus.get("foci"),
        },
        ensure_ascii=False,
    )
    focus_hint = {
        "troubleshooting": (
            "측정값이 아니라 문제 진단 과정을 묻는다. "
            "예: 원하는 표시가 나오지 않았을 때 배선과 IC 연결 상태 중 어떤 부분을 먼저 확인했고, 그 부분부터 점검한 이유는 무엇인가요? "
            "금지: 오실로스코프로 어떤 값을 중점적으로 확인했나요."
        ),
        "measurement": "측정하면서 실제로 어떤 값을 확인했는지 묻는다. 예: 출력 파형을 측정하면서 정상 여부를 확인하기 위해 어떤 값을 중점적으로 확인했나요?",
        "assembly": "납땜·조립 중 실제로 살펴본 부분을 묻는다. 예: 저항과 LED를 납땜할 때 접합 상태가 적절한지 어떤 부분을 확인했나요? '어떻게 판단할 수 있나요'처럼 일반 지식 질문은 금지.",
        "design": "값을 바꾼 실제 이유와 선택 기준을 묻는다. 예: 저항값을 변경할 때 어떤 조건을 기준으로 새로운 값을 선택했나요?",
        "embedded_programming": "프로그램이 의도대로 동작하는지 직접 확인한 방법을 묻는다.",
        "general": "오늘 수행한 작업에서 결과를 확인하기 위해 실제로 거친 과정을 묻는다. 장비·납땜·고장을 만들지 마라.",
    }.get(str(analysis.get("task_type") or "general"), "")
    prompt = f"""공업고 전자과 실습 교사다. 아래 JSON은 학생이 실제로 적은 내용만 담는다.
So What? 질문은 이론 시험이 아니라, 학생이 실제로 한 행동·판단·기준을 회상하게 하는 한 문장이다.
구조: 학생의 실제 작업명 + 수행한 행동 + 판단/기준 한 가지.
우선 표현: 무엇을 확인했나요, 어떤 부분을 주의해서 작업했나요, 어떤 기준으로 상태를 확인했나요, 왜 그 부분을 중요하게 봤나요.
금지 표현: 어떻게 판단할 수 있나요, 일반적으로 어떤 방법이 있나요, 무엇이 중요하다고 생각하나요, 무엇을 배웠나요, 어떻게 느꼈나요.
task_type이 troubleshooting이면 측정값(어떤 값)을 묻지 마라. 점검 순서·먼저 확인한 부분·그 이유를 물어라. 오실로스코프를 썼어도 핵심은 원인 진단이다.
image_analysis가 있으면 사진에서 가장 뚜렷한 첫 장비 하나만 질문에 명시하고 그 장비와 관련된 확인 기준을 물어라. 메모와 충돌하면 메모를 우선하고 사진만으로 작업이나 수치를 단정하지 마라.
학생에게 직접 말하듯 짧은 해요체 한 문장으로 질문해라. 메모를 길게 되풀이하거나 여러 질문을 한꺼번에 하지 마라.\n{"회로도와 배선을 어떻게 비교했는지만 물어라. 예시: 배선이 회로도와 일치하는지 어떻게 확인했나요?" if wiring else ""}
이번 작업 유형 힌트: {focus_hint}
질문 초점(이 중에서 하나만): {', '.join(focus.get('foci') or [])}
JSON에 없는 장비·고장·작업을 가정하지 마라. problem_occurred가 false이면 고장·오류 원인을 묻지 마라.
고등학생이 이해할 한 문장으로 물음표로 끝내라.

분석 JSON:
{payload}
"""
    try:
        import google.generativeai as genai

        genai.configure(api_key=key)
        raw = gemini_generate_text(
            genai,
            prompt,
            generation_config={"temperature": 0.2, "max_output_tokens": 512},
        )
        line = " ".join(x.strip() for x in (raw or "").splitlines() if x.strip())
        if "?" in line or "？" in line:
            q_idx = max(line.rfind("?"), line.rfind("？"))
            line = line[: q_idx + 1].strip()
        target = _measurement_photo_focus(analysis)
        if target and (target not in line or any(x != target and x in line for x in analysis.get("equipment", []) if x)):
            return f"사진에 나온 {target}에서 어떤 값을 확인했고, 그 값이 적절하다고 판단한 기준은 무엇인가요?"
        if wiring and (len(line) > 52 or not re.search(r"배선|전원선|핀|신호선|연결", line)
                       or re.search(r"확인한 어떤|어떤 기준을 적용|이유|먼저|왜|하고,|하며,", line)):
            return fb
        if _so_what_question_ok(line, analysis):
            return line
    except Exception:
        pass
    return fb


def generate_now_what_question(
    analysis: dict[str, Any],
    turn1_question: str,
    turn1_answer: str,
    *,
    api_key: str | None = None,
    allowed: bool = True,
) -> str:
    """Turn 2: Now What? — Turn 1 답변의 핵심을 다음 실습으로 옮긴다. 실패 시 1회 재시도."""
    if not allowed:
        return ""
    ana = analysis if isinstance(analysis, dict) else {}
    a1 = (turn1_answer or "").strip()
    photo = ana.get("photo_relevance") if isinstance(ana.get("photo_relevance"), dict) else {}
    _log.info(
        "NOW_WHAT_CONTEXT what=%s image=%s photo=%s ncs=%s so_q=%s so_a=%s",
        str(ana.get("raw_input") or "")[:300],
        ana.get("image_analysis"),
        photo.get("detected"),
        ana.get("ncs_unit"),
        str(turn1_question or "")[:180],
        a1[:300],
    )
    if _wiring_focus(ana, turn1_question) and "전원" in a1 and "신호" in a1:
        return "다음 실습에서는 전원선과 신호선을 어떤 순서로 점검할 건가요?"
    fb = fallback_now_what_question(ana, a1)
    key = resolve_google_api_key(api_key)
    if not key:
        return _finalize_now_what_question(fb, ana, a1)

    def _ask(extra: str) -> str | None:
        payload = json.dumps(
            {
                "what_raw_input": ana.get("raw_input"),
                "image_analysis": ana.get("image_analysis"),
                "photo_relevance": photo,
                "equipment": ana.get("equipment"),
                "ncs_unit": ana.get("ncs_unit"),
                "task_type": ana.get("task_type"),
                "task": ana.get("task"),
                "so_what_question": turn1_question,
                "so_what_answer": a1,
            },
            ensure_ascii=False,
        )
        prompt = f"""공업고 전자과 실습 교사다. Now What? 질문 1개만 출력한다. 쉬운 해요체로 50자 안에서 다음에 할 행동 하나만 묻고 실습 내용을 길게 나열하지 마라.
반드시 아래 다섯 가지를 함께 보고 질문한다. 하나만 보고 만들지 마라.
- 최초 학생 실습내용(What): what_raw_input
- 실습 사진 분석 결과: image_analysis, photo_relevance, equipment
- 추천된 NCS 능력단위: ncs_unit
- So What 질문: so_what_question
- 학생의 최종 So What 답변: so_what_answer

Now What은 방금 수행한 실무 경험을 다음 유사 실무상황에 어떻게 적용하거나 개선할 것인지 묻는다.
같은 직무·같은 작업(조립이면 다음 조립, 측정이면 다음 측정, 고장 진단이면 다음 진단)만 말한다.
So What에서 학생이 밝힌 판단·확인 기준을 다음 유사 상황에 어떻게 쓸지 묻는다.
So What 답변에 나온 단어 하나만 떼어 학생이 하지 않은 다른 작업으로 바꾸지 마라.
실습이 회로 조립·납땜이면 부품 정리, 분류, 찾기 쉬운 보관으로 질문을 바꾸지 마라.
답변 원문을 따옴표로 복사하거나, 글자를 잘라 '…'으로 붙이지 마라.
task_type이 troubleshooting이면 다음에도 비슷한 문제를 더 체계적으로 진단하도록 점검 순서를 어떻게 정할지 묻는다.
답변에 없는 개념을 새로 붙이지 마라. 금지 예: 안정성, 왜곡, 진폭, Time/Div, 노이즈, 오차, 불량, 새 장비.
금지: '다음에 무엇을 개선하고 싶나요?' 고정문구, 형식적 칭찬, 잘린 인용(‘확인했습...’을).

질문을 출력하기 전에 내부적으로 아래 네 가지를 확인하고, 하나라도 아니면 그 질문을 버리고 다시 써라. 점검 문장은 출력하지 마라.
- 이 질문이 원래 실습내용과 동일한 직무·작업 맥락인가?
- So What에서 성찰한 판단이나 기준과 연결되는가?
- 다음 유사 실무상황에서의 적용·개선 행동을 묻고 있는가?
- 학생이 하지 않은 새로운 경험을 만들어내고 있지는 않은가?

한 문장, 물음표로 끝.
{extra}

맥락 JSON:
{payload}
"""
        import google.generativeai as genai

        genai.configure(api_key=key)
        raw = gemini_generate_text(
            genai,
            prompt,
            generation_config={"temperature": 0.2, "max_output_tokens": 512},
        )
        line = " ".join(x.strip() for x in (raw or "").splitlines() if x.strip())
        if "?" in line or "？" in line:
            q_idx = max(line.rfind("?"), line.rfind("？"))
            line = line[: q_idx + 1].strip()
        return line or None

    try:
        q = _ask("")
        if q and _now_what_question_ok(q, ana, a1):
            return _finalize_now_what_question(q, ana, a1)
        failed = _now_what_check_failures(q or "", ana, a1)
        reason = " / ".join(failed) if failed else "실습 맥락과 맞지 않음"
        _log.info("NOW_WHAT_REJECTED %s", reason)
        retry = _ask(
            "직전 질문은 채택하지 않았다. 탈락 이유: "
            f"{reason}. "
            "원래 실습과 같은 작업만 말하고, So What에서 확인한 판단·기준을 "
            "다음 유사 실무에 어떻게 적용·개선할지 다시 물어라. "
            "답변 속 단어 하나로 학생이 하지 않은 작업을 만들지 마라. "
            "원문 따옴표 인용과 말줄임표 잘라붙이기도 하지 마라."
        )
        if retry and _now_what_question_ok(retry, ana, a1):
            return _finalize_now_what_question(retry, ana, a1)
    except Exception:
        _log.exception("NOW_WHAT_GENERATION_FAILED")
    return _finalize_now_what_question(fb, ana, a1)


_EVALUATION_DRAFT_RE = re.compile(
    r"이해는 부족|부족했|질문이 있었|미흡했|아쉬웠|평가하|충분하지 않|"
    r"성찰이 부족|기준이나 이유에 대한 이해"
)


def compose_reflection_draft_from_answers(
    memo: str,
    turn1_answer: str,
    turn2_answer: str,
) -> dict[str, str]:
    """학생 원문만 문장 형태로 정리한다. 평가·새 사실을 넣지 않는다."""

    def _tidy(text: str, *, future: bool = False) -> str:
        t = re.sub(r"\s+", " ", (text or "").strip())
        t = re.sub(r"^(몰라요?\.?\s*|모르겠(?:어요|다)\.?\s*)", "", t)
        if not t:
            return ""
        t = t.rstrip(".!? ")
        t = re.sub(r"(습니다|했어요)$", "하였다", t)
        if future:
            t = re.sub(r"(겠습니다|겠어요)$", "할 계획이다", t)
        if not re.search(r"(다|요)$", t):
            t = t + ("할 계획이다" if future and "계획" not in t else "다")
        return t + "." if not t.endswith(".") else t

    return {
        "what": _tidy(memo),
        "so_what": _tidy(turn1_answer),
        "now_what": _tidy(turn2_answer, future=True),
    }


def _draft_has_evaluation_language(draft: dict[str, str]) -> bool:
    blob = " ".join(str(draft.get(k) or "") for k in ("what", "so_what", "now_what"))
    return bool(_EVALUATION_DRAFT_RE.search(blob))


def generate_reflection_draft(
    analysis: dict[str, Any],
    turn1_answer: str,
    turn2_answer: str,
    *,
    api_key: str | None = None,
) -> dict[str, str]:
    """What / So What / Now What 초안. 입력에 없는 사실은 추가하지 않는다."""
    empty = {"what": "", "so_what": "", "now_what": ""}
    memo = str(analysis.get("raw_input") or "").strip()
    a1 = (turn1_answer or "").strip()
    a2 = (turn2_answer or "").strip()
    if not (memo or a1 or a2):
        return dict(empty)
    fallback = compose_reflection_draft_from_answers(memo, a1, a2)
    key = resolve_google_api_key(api_key)
    if not key:
        return fallback
    payload = json.dumps(
        {
            "raw_input": memo,
            "equipment": analysis.get("equipment"),
            "turn1_answer": a1,
            "turn2_answer": a2,
        },
        ensure_ascii=False,
    )
    prompt = f"""공업고 전자 실습 일지를 What–So What–Now What 구조로 정리한다.
JSON만 출력. 키: what, so_what, now_what (한국어 순수 텍스트).
- what: 학생이 실제로 수행했다고 적은 경험만.
- so_what: 학생이 So What에서 말한 판단·기준·방법만.
- now_what: 학생이 Now What에서 말한 향후 적용·개선 계획만.
문장을 다듬을 수는 있으나 의미를 새로 추가하지 마라.
금지: 학생의 부족함을 평가하는 문장, 말하지 않은 계획, 하지 않은 판단,
질문이 있었다는 사실, 새 장비/수치/행동.
예: '이해가 부족했다', '질문이 있었으므로' 금지.
정보가 부족하면 완벽한 성찰문을 만들지 말고 학생 문장을 짧게 정리하라.

자료:
{payload}
"""
    try:
        import google.generativeai as genai

        genai.configure(api_key=key)
        raw = gemini_generate_text(
            genai,
            prompt,
            generation_config={
                "temperature": 0.2,
                "max_output_tokens": 2048,
                "response_mime_type": "application/json",
            },
        )
        obj = _parse_analysis_json(raw or "")
        if not obj:
            raw = gemini_generate_text(
                genai,
                prompt,
                generation_config={"temperature": 0.2, "max_output_tokens": 2048},
            )
            obj = _parse_analysis_json(raw or "") or {}
        else:
            obj = obj or {}
        out = {
            "what": str(obj.get("what") or "").strip(),
            "so_what": str(obj.get("so_what") or "").strip(),
            "now_what": str(obj.get("now_what") or "").strip(),
        }
        if not (out["what"] or out["so_what"] or out["now_what"]):
            return fallback
        if _draft_has_evaluation_language(out):
            return fallback
        return out
    except Exception:
        return fallback



def _strip_magic_draft_markdown(s: str) -> str:
    """Magic Draft·JSON 값에서 마크다운 강조 기호를 제거."""
    if not s:
        return s
    out = s
    out = re.sub(r"\*\*([^*]+)\*\*", r"\1", out)
    out = re.sub(r"\*([^*]+)\*", r"\1", out)
    out = re.sub(r"__([^_]+)__", r"\1", out)
    return out


def _parse_magic_draft_json_or_tags(raw: str) -> dict[str, str]:
    """모델 출력(JSON 우선, 실패 시 [배경] 태그 문자열)을 dict로 정규화."""
    empty = {"background": "", "solution": "", "reflection": ""}
    if not (raw or "").strip():
        return dict(empty)
    t = raw.strip()
    t = re.sub(r"^```(?:json)?\s*", "", t, flags=re.IGNORECASE)
    t = re.sub(r"\s*```\s*$", "", t)
    try:
        start = t.index("{")
        end = t.rindex("}") + 1
        obj = json.loads(t[start:end])
        return {
            "background": _strip_magic_draft_markdown(str(obj.get("background", "") or "")),
            "solution": _strip_magic_draft_markdown(str(obj.get("solution", "") or "")),
            "reflection": _strip_magic_draft_markdown(str(obj.get("reflection", "") or "")),
        }
    except (ValueError, json.JSONDecodeError, KeyError):
        pass
    if "[배경]" in t or "[해결]" in t or "[성과]" in t:
        return {
            "background": _strip_magic_draft_markdown(extract_bsr_section(t, "배경")),
            "solution": _strip_magic_draft_markdown(extract_bsr_section(t, "해결")),
            "reflection": _strip_magic_draft_markdown(extract_bsr_section(t, "성과")),
        }
    return dict(empty)


def generate_bsr_draft_from_keywords(
    raw_text: str,
    detected_tools: list,
    api_key: str,
) -> dict[str, str]:
    """
    짧은 메모·키워드와 사진 인식으로 What–So What–Now What 초안을 생성한다.
    구 호출부를 위해 background/solution/reflection 키도 함께 반환한다.
    """
    key = (api_key or "").strip() or resolve_google_api_key()
    empty = {"background": "", "solution": "", "reflection": "", "what": "", "so_what": "", "now_what": ""}
    if not key or not (raw_text or "").strip():
        return dict(empty)

    analysis = analyze_practice_experience(raw_text, detected_tools or [], "", api_key=key)
    draft = generate_reflection_draft(analysis, "", "", api_key=key)
    if not (draft.get("what") or draft.get("so_what") or draft.get("now_what")):
        raise RuntimeError(
            "성찰 JSON 파싱 후 What·So What·Now What이 모두 비었습니다."
        )
    return {
        "what": draft.get("what", ""),
        "so_what": draft.get("so_what", ""),
        "now_what": draft.get("now_what", ""),
        "background": draft.get("what", ""),
        "solution": draft.get("so_what", ""),
        "reflection": draft.get("now_what", ""),
    }


def _parse_evidence_score_0_100(text: str | None) -> float | None:
    """모델 출력에서 0~100 점수 파싱."""
    if not text:
        return None
    t = text.strip()
    t = re.sub(r"^```(?:json)?\s*", "", t, flags=re.IGNORECASE)
    t = re.sub(r"\s*```\s*$", "", t)
    try:
        start = t.index("{")
        end = t.rindex("}") + 1
        obj = json.loads(t[start:end])
        s = obj.get("score")
        if s is not None:
            v = float(s)
            return min(100.0, max(0.0, v))
    except (ValueError, json.JSONDecodeError, KeyError):
        pass
    m = re.search(r"(?:score|점수)\s*[:=]\s*(\d{1,3})", t, re.I)
    if m:
        return min(100.0, max(0.0, float(m.group(1))))
    m2 = re.search(r"\b(\d{1,3})\b", t)
    if m2:
        v = int(m2.group(1))
        if 0 <= v <= 100:
            return float(v)
    return None


def check_evidence_validity(
    image_file,
    content: str,
    *,
    api_key: str | None = None,
) -> float:
    """
    실습 사진(들)과 [배경] 글의 증거 적합성을 0~100으로 추정.
    image_file은 단일 UploadedFile 또는 List[UploadedFile] 모두 허용.
    여러 장이 들어오면 모든 사진을 같은 실습 컨텍스트로 묶어 한 번에 평가한다.
    API 실패·이미지 오류 시 중립값(75)을 반환해 UI가 과도하게 경고하지 않게 한다.
    """
    key = resolve_google_api_key(api_key)
    bg = extract_background_section(content)
    if not key or not bg.strip():
        return 75.0

    files = image_file if isinstance(image_file, (list, tuple)) else [image_file]
    files = [f for f in files if f is not None]
    if not files:
        return 75.0

    try:
        pil_imgs, _fp = uploaded_files_to_gemini_pil_images(files)
        if not pil_imgs:
            return 75.0
    except Exception:
        return 75.0

    photo_phrase = (
        f"**사진 {len(pil_imgs)}장(같은 실습 시간에 찍은 사진들)**"
        if len(pil_imgs) > 1
        else "**사진 한 장**"
    )
    multi_extra = (
        "\n사진이 여러 장이라면, 모두를 **같은 실습 상황의 증거**로 보고 종합해서 판단하라."
        " 한 장이라도 본문과 잘 맞으면 점수를 너무 박하게 주지 말 것."
        if len(pil_imgs) > 1
        else ""
    )
    prompt = f"""당신은 공업고 전기·전자과 실습 평가를 돕는 조교이다.
학생이 제출한 {photo_phrase}과 **실습 일지 본문**이 서로 **적절한 증거 관계**인지 평가하라.

본문에 서술된 활동·장비·상황이 사진에 보이는 내용과 논리적으로 맞는가?
(예: 본문은 PLC 실습인데 사진만 납땜이면 낮은 점수){multi_extra}

[학생 실습 기록]
{bg[:6000]}

출력 규칙: **JSON 한 줄만** 출력한다.
형식: {{"score": 정수(0~100), "reason": "한 줄 한국어 이유"}}
score 기준: 80~100 매우 일치, 50~79 부분 일치, 0~49 사진이 본문 증거로 부적절"""

    try:
        import google.generativeai as genai

        genai.configure(api_key=key)
        gc = {"temperature": 0.15, "max_output_tokens": 256}
        safety = gemini_safety_settings_block_none()
        gen_kwargs: dict = {"generation_config": gc}
        if safety:
            gen_kwargs["safety_settings"] = safety
        raw = ""
        used_model = ""
        for name in resolved_gemini_model_candidates(genai):
            try:
                model = get_gemini_model(genai, name)
                if model is None:
                    if name == GEMINI_PRIMARY_MODEL:
                        _log.warning("Gemini evidence-score primary unavailable: %s", name)
                    continue
                pil_rgb = [p.convert("RGB").copy() for p in pil_imgs]
                for p in pil_rgb:
                    try:
                        p.load()
                    except Exception:
                        pass
                payload = [prompt, *pil_rgb]
                response = model.generate_content(payload, **gen_kwargs)
                raw = extract_generate_content_text(response)
                if raw:
                    used_model = name
                    _note_gemini_model(name, reason="evidence-score")
                    break
            except Exception as e:
                if name == GEMINI_PRIMARY_MODEL:
                    _log.warning("Gemini evidence-score primary failed: %s", e)
                continue
        parsed = _parse_evidence_score_0_100(raw)
        if parsed is not None:
            return parsed
    except Exception:
        pass
    return 75.0


def _compress_bsr_for_school_record_summary(bsr: str, *, max_per_section: int = 180) -> str:
    """세특·교사 의견용으로 성찰 본문만 짧게 압축. 메타 JSON 제외."""
    rec = parse_reflection_record(bsr)
    if rec["format"] == "wswnw":
        pairs = (("What", rec.get("what")), ("So What", rec.get("so_what")), ("Now What", rec.get("now_what")))
    elif rec["format"] == "legacy_bsr":
        pairs = (
            ("배경", rec.get("legacy_background")),
            ("해결", rec.get("legacy_solution")),
            ("성과", rec.get("legacy_reflection")),
        )
    else:
        pairs = ()
    parts: list[str] = []
    for label, t in pairs:
        body = str(t or "").strip()
        if not body:
            continue
        one = re.sub(r"\s+", " ", body)
        if len(one) > max_per_section:
            one = one[: max_per_section - 1] + "…"
        parts.append(f"{label}:{one}")
    if parts:
        return " | ".join(parts)
    flat = re.sub(r"\s+", " ", get_reflection_body(bsr))
    if len(flat) > 420:
        return flat[:419] + "…"
    return flat


def _select_logs_for_school_record_summary(logs: list[dict], *, max_entries: int = 32) -> list[dict]:
    """일지가 많을 때 최근·능력단위별 대표 샘플만 선택."""
    if len(logs) <= max_entries:
        return list(logs)

    def _sort_key(r: dict) -> tuple[str, int]:
        d = str(r.get("date") or "").strip()
        lid = int(r.get("id") or 0) if str(r.get("id") or "").isdigit() else 0
        return (d, lid)

    sorted_logs = sorted(logs, key=_sort_key)
    recent = sorted_logs[-12:]
    unit_counts: dict[str, int] = {}
    for r in sorted_logs:
        u = str(r.get("ncs_unit") or "").strip() or "(미분류)"
        unit_counts[u] = unit_counts.get(u, 0) + 1
    top_units = sorted(unit_counts.keys(), key=lambda u: (-unit_counts[u], u))[:6]

    picked: list[dict] = []
    seen_ids: set[int | str] = set()
    for u in top_units:
        unit_logs = [r for r in sorted_logs if (str(r.get("ncs_unit") or "").strip() or "(미분류)") == u]
        for r in unit_logs[-2:]:
            rid = r.get("id", id(r))
            if rid in seen_ids:
                continue
            seen_ids.add(rid)
            picked.append(r)
    for r in recent:
        rid = r.get("id", id(r))
        if rid in seen_ids:
            continue
        seen_ids.add(rid)
        picked.append(r)
        if len(picked) >= max_entries:
            break
    picked.sort(key=_sort_key)
    return picked[:max_entries]


def summarize_logs_for_school_record(
    logs: list[dict],
    *,
    max_chars: int = 10000,
) -> tuple[str, dict[str, Any]]:
    """
    AI 전달용 실습 일지 요약본과 통계 메타데이터를 반환한다.

    반환: (요약 텍스트, {"total_logs", "sampled_logs", "unit_stats", ...})
    """
    try:
        from constants import NCS_DB
    except ImportError:
        NCS_DB = {}

    if not logs:
        return "", {"total_logs": 0, "sampled_logs": 0, "unit_stats": []}

    unit_counts: dict[str, int] = {}
    for r in logs:
        u = str(r.get("ncs_unit") or "").strip() or "(미분류)"
        unit_counts[u] = unit_counts.get(u, 0) + 1

    unit_stats: list[dict[str, Any]] = []
    for u, cnt in sorted(unit_counts.items(), key=lambda x: (-x[1], x[0])):
        meta = NCS_DB.get(u, {}) if u != "(미분류)" else {}
        unit_stats.append(
            {
                "unit": u,
                "count": cnt,
                "code": meta.get("code", ""),
                "keywords": (meta.get("keywords") or [])[:8],
            }
        )

    sampled = _select_logs_for_school_record_summary(logs)
    lines: list[str] = []
    lines.append("[능력단위별 실습 빈도]")
    for st in unit_stats[:10]:
        code = st.get("code") or "코드 미상"
        kws = ", ".join(st.get("keywords") or []) or "키워드 없음"
        lines.append(f"- {st['unit']} ({code}): {st['count']}회 · 키워드: {kws}")

    lines.append("")
    lines.append(f"[샘플 실습 일지 {len(sampled)}건 / 전체 {len(logs)}건]")
    for i, r in enumerate(sampled, 1):
        date = str(r.get("date") or "")
        unit = str(r.get("ncs_unit") or "").strip() or "(미분류)"
        bsr = (r.get("bsr") or "").strip()
        ratio = r.get("ncs_term_ratio")
        ratio_s = f" · NCS용어비율:{ratio:.0f}%" if isinstance(ratio, (int, float)) else ""
        compact = _compress_bsr_for_school_record_summary(bsr)
        lines.append(f"--- {i}. {date} | {unit}{ratio_s} ---")
        lines.append(compact if compact else "(본문 없음)")

    corpus = "\n".join(lines).strip()
    if len(corpus) > max_chars:
        corpus = corpus[: max_chars - 20] + "\n…[요약 길이 제한]"

    meta = {
        "total_logs": len(logs),
        "sampled_logs": len(sampled),
        "unit_stats": unit_stats,
        "top_unit": unit_stats[0]["unit"] if unit_stats else "",
    }
    return corpus, meta


def generate_seuteuk_from_bsr_logs(
    logs: list[dict],
    student_label: str,
    *,
    api_key: str | None = None,
) -> str | None:
    """
    BSR 로그를 요약·샘플링해 학교생활기록부용 세특(세부능력 및 특기사항) 서술 초안 생성.
    실패 시 None.
    """
    if not logs:
        return None
    corpus, meta = summarize_logs_for_school_record(logs)
    if not corpus.strip():
        return None
    top_unit = str(meta.get("top_unit") or "").strip() or "해당 NCS 능력단위"

    prompt = f"""당신은 고등학교 전기·전자과 담임 및 현장교사를 돕는 기술사이다.
아래는 한 학생의 NCS 기반 실습 성찰 일지를 토큰 절약을 위해 요약·샘플링한 자료이다.
이 자료를 바탕으로 **학교생활기록부의 「세부능력 및 특기사항」(세특)**에 들어갈 서술형 문단을 작성하라.

학생: {student_label}
전체 실습 횟수: {meta.get("total_logs", 0)}회
분석에 사용한 샘플: {meta.get("sampled_logs", 0)}건
일지 분석상 가장 많이 수행한 NCS 능력단위: {top_unit}

[실습 일지 요약]
{corpus}

작성 지침:
- 학생 일지 데이터를 분석하여 **가장 많이 수행한 NCS 능력단위**를 파악하고, 생성되는 세특 내용의 **첫 부분이나 핵심 문장 안에 반드시 대괄호**를 사용하여 **[{top_unit}]** 형태로 해당 능력단위명을 표기하라.
- 단순히 '무엇을 했다'는 활동 나열이 아니라, **오류·이상 징후·시운전 문제를 해결하는 과정**에서 드러난 **기술적 성장**과 **메타인지적 태도**(원인 가설, 점검 순서, 측정·대조, 개선)를 중심으로 서술한다.
- 전기·전자 실습에 맞는 용어(접지, 인터록, 파형, 쇼트 등)를 자연스럽게 쓴다.
- 2~5문장, 평서체·기재요령에 맞는 격식, 과장·미사여구 금지.
- 제목·번호·글머리표 없이 본문만 출력한다(능력단위 표기용 대괄호는 허용)."""

    return _gemini_text(prompt, api_key, temperature=0.42, max_tokens=2048)


TEACHER_COMMENT_GEMINI_MODELS: tuple[str, ...] = (
    GEMINI_PRIMARY_MODEL,
    "gemini-2.5-flash-lite",
    "gemini-2.0-flash",
    "gemini-1.5-flash",
    "gemini-1.5-flash-latest",
    "gemini-1.5-flash-002",
)


def looks_like_complete_korean_utterance(text: str) -> bool:
    """응답 전체가 완전한 종결로 끝나는지 본다. 중간 마침표만으로는 True가 아니다."""
    t = (text or "").strip()
    if len(t) < 12:
        return False
    if t.endswith("…") or t.endswith("..."):
        return False
    return bool(re.search(r"(?:[.!?。！？]|다|요|까|죠|함|됨)\s*$", t))


def trim_to_last_complete_korean_sentence(text: str) -> str:
    """불완전한 마지막 조각을 버리고, 앞에서부터 완전히 끝난 문장만 남긴다."""
    t = re.sub(r"\s+", " ", (text or "").strip())
    if not t:
        return ""
    if looks_like_complete_korean_utterance(t):
        return t
    for i in range(len(t) - 1, 11, -1):
        prefix = t[:i].rstrip()
        if looks_like_complete_korean_utterance(prefix):
            return prefix
    return ""


def _gemini_text_with_models(
    prompt: str,
    api_key: str | None,
    model_names: tuple[str, ...],
    *,
    temperature: float = 0.35,
    max_tokens: int = 768,
) -> str | None:
    """지정 모델 순서로 generateContent를 시도한다. 중간에 끊긴 응답은 다음 모델로 넘긴다."""
    key = resolve_google_api_key(api_key)
    if not key or not (prompt or "").strip():
        return None
    try:
        import google.generativeai as genai

        genai.configure(api_key=key)
        safety = gemini_safety_settings_block_none()
        configs: tuple[dict, ...] = (
            {"temperature": temperature, "max_output_tokens": max_tokens},
        )
        incomplete_best: str | None = None
        for name in model_names:
            model = get_gemini_model(genai, name)
            if model is None:
                if name == GEMINI_PRIMARY_MODEL:
                    _log.warning("Gemini teacher-path primary unavailable: %s", name)
                continue
            for gc in configs:
                try:
                    kwargs: dict = {"generation_config": dict(gc)}
                    if safety:
                        kwargs["safety_settings"] = safety
                    response = model.generate_content(prompt, **kwargs)
                    text = extract_generate_content_text(response)
                    if not text:
                        continue
                    fr = None
                    try:
                        cands = getattr(response, "candidates", None) or []
                        if cands:
                            fr = getattr(cands[0], "finish_reason", None)
                    except Exception:
                        fr = None
                    cleaned = re.sub(r"\s+", " ", text.strip())
                    if _finish_reason_is_max_tokens(fr) or not looks_like_complete_korean_utterance(
                        cleaned
                    ):
                        if incomplete_best is None or len(cleaned) > len(incomplete_best):
                            incomplete_best = cleaned
                        continue
                    _note_gemini_model(name, reason="teacher-path")
                    return cleaned
                except Exception as e:
                    if name == GEMINI_PRIMARY_MODEL:
                        _log.warning("Gemini teacher-path primary failed: %s", e)
                    continue
        extra = gemini_generate_text(
            genai,
            prompt,
            generation_config={"temperature": temperature, "max_output_tokens": max_tokens},
        )
        if extra:
            cleaned = re.sub(r"\s+", " ", extra.strip())
            if looks_like_complete_korean_utterance(cleaned):
                return cleaned
            if incomplete_best is None or len(cleaned) > len(incomplete_best):
                incomplete_best = cleaned
        return incomplete_best
    except Exception:
        pass
    return None


def _teacher_comment_keyword_fallback(student_label: str, meta: dict[str, Any]) -> str:
    """Gemini 실패 시 태도·인성 중심 종합의견 폴백."""
    total = int(meta.get("total_logs") or 0)
    return (
        f"{student_label}은(는) 한 학기 동안 {total}회의 실습 활동에 성실히 참여하였다. "
        "실습 중 어려움이 생겨도 포기하지 않고 원인을 차근차근 확인하려는 끈기를 보였으며, "
        "측정·점검 과정에서 안전 수칙을 지키려는 태도가 점차 안정되었다. "
        "동료와의 협력 상황에서 맡은 역할을 다하고, 실수를 성찰해 다음 실습에 반영하려는 "
        "자세가 돋보였다. 앞으로도 책임감 있는 실습 태도를 유지하며 성장하기를 기대한다."
    )


def generate_teacher_comprehensive_comment_draft(
    logs: list[dict],
    student_label: str,
    *,
    api_key: str | None = None,
) -> str:
    """
    실습 일지를 요약·분석해 「행동 특성 및 종합의견」 초안(3~5문장) 생성.
    Gemini 1.5 Flash 우선, 태도·인성 중심. 문장 중간 잘림은 재시도·절단 제거로 처리.
    """
    if not logs:
        return "해당 학생의 저장된 실습 일지가 없어 종합의견 초안을 작성할 수 없습니다."

    corpus, meta = summarize_logs_for_school_record(logs)
    if not corpus.strip():
        return _teacher_comment_keyword_fallback(student_label, meta)

    prompt = f"""너는 직업계고 교사야. 학생의 한 학기 실습 일지 데이터를 분석해서 '행동 특성 및 종합의견' 초안을 작성해 줘.
세특처럼 기술적인 세부 내용(NCS)보다는 학생의 실습 태도, 끈기, 문제해결 과정, 팀워크, 안전 수칙 준수 등 인성 및 태도적 측면에서의 성장에 초점을 맞춰서 작성해.

학생: {student_label}
전체 실습 횟수: {meta.get("total_logs", 0)}회
분석 샘플: {meta.get("sampled_logs", 0)}건

[실습 일지 요약]
{corpus}

출력 규칙:
- 「행동 특성 및 종합의견」에 바로 기재할 수 있는 평서체 한 단락만 출력한다.
- NCS 코드·기술 용어 나열은 최소화하고, 태도·인성·성장 중심으로 쓴다.
- 약 3~5문장, 교사가 검토·수정하기 적당한 길이.
- 일지에 없는 사실을 지어내지 않는다.
- 반드시 완전한 문장으로 끝낸다. 문장 중간에서 멈추지 않는다.
- 제목·번호·글머리표·따옴표 없이 본문만 출력한다."""

    raw = None
    for _attempt in range(2):
        candidate = _gemini_text_with_models(
            prompt,
            api_key,
            TEACHER_COMMENT_GEMINI_MODELS,
            temperature=0.4,
            max_tokens=2048,
        )
        if not candidate:
            continue
        text = re.sub(r"\s+", " ", candidate.strip())
        raw = text
        if looks_like_complete_korean_utterance(text) and len(text) >= 60:
            return text

    if raw:
        trimmed = trim_to_last_complete_korean_sentence(raw)
        if trimmed and len(trimmed) >= 60:
            return trimmed
    return _teacher_comment_keyword_fallback(student_label, meta)


def _school_record_keyword_fallback(student_label: str, meta: dict[str, Any]) -> str:
    """Gemini 실패 시 규칙 기반 생기부 초안."""
    top = meta.get("top_unit") or "전기·전자 실습"
    total = int(meta.get("total_logs") or 0)
    unit_stats = meta.get("unit_stats") or []
    top3 = ", ".join(f"{s['unit']}({s['count']}회)" for s in unit_stats[:3])
    return (
        f"{student_label}은(는) 학기 동안 {total}회의 NCS 기반 실습 일지를 작성하며 "
        f"주로 {top3 or top} 영역에서 활동하였다. "
        f"반복 실습을 통해 {top} 직무의 기본 절차와 안전 수칙을 익히고, "
        f"측정·점검·오류 원인 추적 과정에서 문제 해결 태도를 보였다. "
        f"실습 기록을 스스로 정리하며 기술적 성장과 메타인지적 성찰을 꾸준히 드러내 "
        f"진로(전기·전자) 탐색과 자기주도 학습 역량을 키워 나가고 있다."
    )


def generate_school_record_draft(
    logs: list[dict],
    student_label: str,
    *,
    api_key: str | None = None,
) -> str:
    """
    누적 실습 일지를 요약·분석해 학교생활기록부 「진로활동」 또는 「자율활동」 문구 초안(~500자) 생성.
    """
    corpus, meta = summarize_logs_for_school_record(logs)
    if not corpus:
        return "해당 학생의 저장된 실습 일지가 없어 생활기록부 초안을 작성할 수 없습니다."

    prompt = f"""당신은 공업고등학교 전기·전자과 담임교사를 돕는 생활기록부 작성 조교이다.
아래는 한 학생의 NCS 기반 실습 포트폴리오(일지)를 토큰 절약을 위해 요약·샘플링한 자료이다.

학생: {student_label}
전체 실습 횟수: {meta.get("total_logs", 0)}회
분석에 사용한 샘플: {meta.get("sampled_logs", 0)}건

[요약 자료]
{corpus}

다음 순서로 **내부 분석**을 수행한 뒤, 최종 출력만 작성하라.
1) 가장 많이 수행한 핵심 직무(NCS 능력단위·코드·키워드 근거)
2) 반복적으로 드러난 강점과 기술적 숙련도
3) 실습 태도·성찰·발전 과정 요약

[출력 규칙]
- **학교생활기록부 「진로활동」 또는 「자율활동」**에 들어갈 서술형 문단 **한 개**만 출력한다.
- 분석 과정·머리말·번호·글머리표·따옴표·마크다운 금지.
- **450~550자(공백 포함)** 내외의 평서체 한국어.
- 없는 사실을 지어내지 말고, 요약 자료에서 합리적으로 추론 가능한 범위만 서술한다.
- 전기·전자·PLC·안전 등 실습 맥락에 맞는 NCS 용어를 2~4개 자연스럽게 포함한다."""

    raw = _gemini_text(prompt, api_key, temperature=0.38, max_tokens=1024)
    if raw and len(raw.strip()) >= 80:
        text = re.sub(r"\s+", " ", raw.strip())
        if len(text) > 580:
            text = text[:577] + "…"
        return text
    return _school_record_keyword_fallback(student_label, meta)


def extract_weak_radar_dimensions(values: list[float]) -> list[dict]:
    """
    5축 점수와 동일한 순서(RADAR_AXES)의 값.
    약점: 해당 축 < 30 이거나, 나머지 4축 평균의 80% 이하(20% 이상 낮음).
    """
    out: list[dict] = []
    n = len(RADAR_AXES)
    if len(values) != n:
        return out
    for j, ax in enumerate(RADAR_AXES):
        v = float(values[j])
        others = [float(values[k]) for k in range(n) if k != j]
        mean_o = sum(others) / len(others)
        if v < 30:
            out.append(
                {"axis": ax, "reason": "30점 미만", "value": v, "others_avg": mean_o}
            )
        elif mean_o > 0 and v <= mean_o * 0.8:
            out.append(
                {
                    "axis": ax,
                    "reason": "타 영역 평균 대비 20% 이상 낮음",
                    "value": v,
                    "others_avg": mean_o,
                }
            )
    return out


def _get_ncs_terms() -> set[str]:
    """constants에서 NCS 전문 용어 수집 (키워드·용어·NCS 표준명)."""
    try:
        from constants import GLOSSARY, NCS_DB, COLLOQUIAL_TO_NCS
    except ImportError:
        return set()
    terms: set[str] = set(GLOSSARY.keys())
    for meta in NCS_DB.values():
        terms.update(meta.get("keywords", []))
    for phrases, ncs_term, _ in COLLOQUIAL_TO_NCS:
        terms.add(ncs_term)
        terms.update(phrases)
    return {t for t in terms if t and len(t) >= 2}


def _highlight_ncs_terms(text: str, terms: set[str]) -> str:
    """텍스트 내 NCS 전문 용어를 <strong>으로 강조. 플레이스홀더로 중첩 방지."""
    if not text or not terms:
        return text.replace("<", "&lt;").replace(">", "&gt;")
    escaped = text.replace("<", "&lt;").replace(">", "&gt;")
    markers: list[tuple[str, str]] = []
    for i, term in enumerate(sorted(terms, key=len, reverse=True)):
        if len(term) < 2 or term not in escaped:
            continue
        ph = f"\x00NCS{i}\x00"
        markers.append((ph, f"<strong style='color:#334155;font-weight:600;border-bottom:1px dotted #94a3b8;'>{term}</strong>"))
        escaped = escaped.replace(term, ph)
    for ph, tag in markers:
        escaped = escaped.replace(ph, tag)
    return escaped


def render_original_vs_refined(original: str, refined: str) -> str:
    """
    다듬기 전(Original)과 다듬은 후(AI Refined)를 나란히 보여주는 HTML.
    메타인지적 성찰 유도: 학생이 일상 언어→전문 용어 치환 과정을 학습.
    """
    orig_html = render_bsr_highlighted(original) if original else "<p style='color:#94a3b8;font-style:italic;'>(내용 없음)</p>"
    ref_html = render_bsr_highlighted(refined) if refined else "<p style='color:#94a3b8;font-style:italic;'>(다듬기 전 내용을 입력한 뒤 'AI 전문 문장으로 다듬기' 버튼을 누르세요)</p>"
    return (
        "<div style='display:grid;grid-template-columns:1fr 1fr;gap:1.5rem;margin:1rem 0;'>"
        "<div style='border:1px solid #e2e8f0;border-radius:8px;padding:1rem;background:#f8fafc;'>"
        "<p style='margin:0 0 0.75rem;font-weight:600;color:#64748b;font-size:0.9em;'>다듬기 전 (Original)</p>"
        f"<div style='font-size:0.9em;'>{orig_html}</div></div>"
        "<div style='border:1px solid #1e3a5f;border-radius:8px;padding:1rem;background:#f0f9ff;'>"
        "<p style='margin:0 0 0.75rem;font-weight:600;color:#1e3a5f;font-size:0.9em;'>다듬은 후 (AI Refined)</p>"
        f"<div style='font-size:0.9em;'>{ref_html}</div></div></div>"
    )


def render_bsr_highlighted(bsr_text: str, highlight_terms: bool = True) -> str:
    """
    BSR 텍스트를 '프로젝트 보고서'의 소제목(Sub-heading) 양식으로 렌더링한다.
    날것의 태그 대신 다음 라벨로 치환된다:
      [What] / [경험]     -> What — 실무 경험
      [So What] / [의미]  -> So What — 판단 및 성찰
      [Now What] / [적용] -> Now What — 향후 적용
      [배경] / [해결] / [성과] -> 이전 형식 라벨 (레거시 일지)
      [체크리스트:] -> NCS 수행준거 점검
      [성찰메타] -> 화면에서 숨김
    highlight_terms=True일 때 NCS 전문 용어를 굵게·밑줄로 강조한다.

    반환 HTML은 독립 실행(HTML 다운로드)·Streamlit 앱 양쪽에서 모두 동작하도록
    인라인 스타일만 사용한다. 소제목은 이모지 없이 좌측 컬러 바 + 하단 헤어라인으로
    구분감을 준다.
    """
    if not bsr_text:
        return ""
    escaped = lambda s: (s or "").replace("<", "&lt;").replace(">", "&gt;")
    ncs_terms = _get_ncs_terms() if highlight_terms else set()

    # 섹션별 색상 포인트 (아이콘 없음 — 진중한 텍스트 전용)
    section_defs = {
        "[What]": ("What — 실무 경험", "#1d4ed8"),
        "[경험]": ("What — 실무 경험", "#1d4ed8"),
        "[So What]": ("So What — 판단 및 성찰", "#b45309"),
        "[의미]": ("So What — 판단 및 성찰", "#b45309"),
        "[Now What]": ("Now What — 향후 적용", "#047857"),
        "[적용]": ("Now What — 향후 적용", "#047857"),
        "[배경]": ("이전 형식 · 실습 배경 및 목표", "#1d4ed8"),
        "[해결]": ("이전 형식 · 수행 과정", "#b45309"),
        "[성과]": ("이전 형식 · 성과 및 성찰", "#047857"),
    }

    # 소제목: 좌측 세로바(Border-left) + 하단 얇은 헤어라인만으로 구분
    def _title_style(accent: str) -> str:
        return (
            "display:block;"
            "font-family:'Noto Sans KR','Segoe UI',sans-serif;"
            f"color:{accent};"
            "font-size:1.02em;font-weight:700;letter-spacing:-0.01em;"
            "margin:1.05rem 0 0.5rem 0;"
            "padding:0.2rem 0 0.45rem 0.75rem;"
            f"border-left:3px solid {accent};"
            f"border-bottom:1px solid {accent}26;"
            "background:transparent;"
        )

    # 본문: 소제목 아래 살짝 들여쓰기하여 보고서처럼 이어짐
    body_style = (
        "padding:0.15rem 0 0.35rem 0.95rem;"
        "color:#334155;line-height:1.8;font-size:0.95em;word-wrap:break-word;"
        "border-left:2px solid #f1f5f9;margin:0 0 0.9rem 0.15em;"
    )
    section_wrap = "display:block;margin:0 0 0.35rem 0;"
    empty_placeholder = (
        "<span style=\"color:#94a3b8;font-style:italic;font-size:0.9em;\">"
        "(내용 없음)</span>"
    )

    def _section_html(tag_key: str, content: str) -> str:
        label, accent = section_defs[tag_key]
        cnt = _highlight_ncs_terms(content.strip(), ncs_terms) if ncs_terms else escaped(content.strip())
        if not (cnt or "").strip():
            cnt = empty_placeholder
        return (
            f"<section style='{section_wrap}'>"
            f"<h4 style='{_title_style(accent)}'>{label}</h4>"
            f"<div style='{body_style}'>{cnt}</div>"
            f"</section>"
        )

    def _checklist_html(raw: str) -> str:
        # raw: "[체크리스트: a; b; c]"
        accent = "#475569"
        inner = raw[len("[체크리스트:"):].rstrip("]").strip()
        items = [s.strip() for s in re.split(r"[;·,]", inner) if s.strip()]
        if items:
            items_html = (
                "<ul style=\"margin:0;padding:0 0 0 1.1rem;line-height:1.75;list-style:square;\">"
                + "".join(
                    f"<li style=\"margin:0.15rem 0;color:#334155;font-size:0.95em;\">"
                    f"{escaped(it)}</li>"
                    for it in items
                )
                + "</ul>"
            )
        else:
            items_html = empty_placeholder
        return (
            f"<section style='{section_wrap}'>"
            f"<h4 style='{_title_style(accent)}'>NCS 수행준거 점검</h4>"
            f"<div style='{body_style}'>{items_html}</div>"
            f"</section>"
        )

    parts = re.split(
        r"(\[What\]|\[So What\]|\[Now What\]|\[경험\]|\[의미\]|\[적용\]|"
        r"\[배경\]|\[해결\]|\[성과\]|\[성찰메타\]|\[체크리스트:[^\]]*\])",
        bsr_text,
    )
    result: list[str] = []
    i = 0
    while i < len(parts):
        p = parts[i]
        if p == "[성찰메타]":
            i += 2 if i + 1 < len(parts) else 1
            continue
        if p in section_defs:
            content = parts[i + 1] if i + 1 < len(parts) else ""
            result.append(_section_html(p, content))
            i += 2
        elif p.startswith("[체크리스트:"):
            result.append(_checklist_html(p))
            i += 1
        else:
            if p and p.strip():
                # 태그 밖의 자유 텍스트는 일반 본문 문단으로
                result.append(
                    f"<p style='color:#334155;line-height:1.75;font-size:0.95em;margin:0 0 0.5rem 0;'>"
                    f"{escaped(p).strip()}</p>"
                )
            i += 1

    return (
        "<div class='bsr-report' style=\"line-height:1.75;color:#1e293b;\">"
        + "".join(result).replace("\n", "<br/>")
        + "</div>"
    )


def _detected_tools_to_str(detected_tools: list[dict] | list[str] | None) -> str:
    """사진 분석 결과(장비 목록)를 프롬프트용 문자열로."""
    if not detected_tools:
        return "(인식된 장비 없음)"
    lines: list[str] = []
    for d in detected_tools[:12]:
        if isinstance(d, dict):
            lines.append(f"- {d.get('객체', '—')} (신뢰도 {d.get('신뢰도', '—')})")
        else:
            lines.append(f"- {d}")
    return "\n".join(lines)


def _parse_numbered_lines(text: str, max_items: int = 3) -> list[str]:
    """모델 출력에서 질문 줄만 추출 (번호·불릿 제거)."""
    out: list[str] = []
    for raw in (text or "").splitlines():
        line = raw.strip()
        if not line:
            continue
        line = re.sub(r"^[\d]+[\.\)]\s*", "", line)
        line = re.sub(r"^[-•*]\s*", "", line)
        if len(line) >= 8:
            out.append(line)
        if len(out) >= max_items:
            break
    return out


def _gemini_text(prompt: str, api_key: str | None, *, temperature: float = 0.35, max_tokens: int = 768) -> str | None:
    key = resolve_google_api_key(api_key)
    if not key or not (prompt or "").strip():
        return None
    try:
        import google.generativeai as genai

        genai.configure(api_key=key)
        return gemini_generate_text(
            genai,
            prompt,
            generation_config={"temperature": temperature, "max_output_tokens": max_tokens},
        )
    except Exception:
        pass
    return None


def get_ai_scaffolding(
    content: str,
    detected_tools: list[dict] | list[str] | None,
    ncs_unit: str,
    *,
    prior_radar_axes: list[str] | None = None,
    prior_radar_values: list[float] | None = None,
    api_key: str | None = None,
) -> list[str]:
    """
    학생 초안·인식 장비·NCS 단위·(선택) 누적 레이더를 통합 문맥으로 역질문 3개 생성.
    RECOMMENDED_QA 고정 리스트 대신 Gemini 사용, 실패 시 휴리스틱 폴백.
    """
    key = resolve_google_api_key(api_key)
    tools_str = _detected_tools_to_str(detected_tools)
    unit = (ncs_unit or "").strip() or "(미선택)"
    body = (content or "").strip() or "(학생 입력 없음)"

    if (
        prior_radar_axes
        and prior_radar_values
        and len(prior_radar_axes) == len(prior_radar_values)
        and len(prior_radar_values) == len(RADAR_AXES)
    ):
        pairs = ", ".join(f"{a}: {v}점" for a, v in zip(prior_radar_axes, prior_radar_values))
        weak_info = extract_weak_radar_dimensions(list(prior_radar_values))
        weak_str = (
            ", ".join(
                f"{w['axis']}({w['reason']}, {w['value']:.0f}점)"
                for w in weak_info
            )
            if weak_info
            else "누적 기준으로 두드러진 상대 약점 없음 또는 기록 부족"
        )
        radar_block = f"""
[누적 실습 기록 기준 최근 레이더 점수(0~100) — 개인화 참고]
- 축별 점수: {pairs}
- 상대적 약점 후보: {weak_str}
"""
    else:
        radar_block = "[누적 레이더 정보 없음 — 아래 '이전 약점 연계' 질문은 생략 가능]"

    prompt = f"""너는 공업고 전자과 교사다. 아래 **통합 문맥**(초안·사진 인식 장비·누적 역량)을 하나의 실습 상황으로 해석하고, 기술적으로 구체적인 역질문을 정확히 3개만 작성해라.

[학생이 작성한 초안]
{body}

[사진에서 인식된 장비]
{tools_str}

{radar_block}

[선택·매칭된 NCS 능력단위]
{unit}

핵심 지시:
- 학생이 업로드한 사진의 장비와 초안의 현상·측정값·증상을 **서로 연결**해 질문을 만든다.
- 단순히 "무엇을 했는지"를 묻지 말고, **'왜 그런 파형·전압·동작이 나왔는지'**, **트러블슈팅 과정에서 어떤 기술적 판단을 했는지'**, **가설과 검증 순서는 어떻게 짰는지** 등 메타인지·원인 분석을 자극하는 질문을 포함한다.
- **학생의 이전 기록에서 점수가 낮았던 역량 축(예: 안전)이 있다면**, 오늘 실습 내용과 **연결하여 그 부분을 보완할 수 있는 질문을 1개 포함**한다. (예: 지난번엔 안전 점수가 낮았는데, 오늘 회로 시험 전 LOTO 체크는 어떻게 했나요?) — 누적 레이더 정보가 없거나 약점이 없으면 이 항목은 다른 기술 질문으로 채운다.
- 전자과 실습에 맞는 전문 용어(접지, 쇼트, 극성, 파형, 리플, 인터록, 래더, 입출력 등)를 상황에 맞게 사용한다.
- 오실로스코프·파형이 언급되면 전압·주기·노이즈·트리거·왜곡 등과 연결된 질문을 포함할 수 있다.
- 회로 조립·브레드보드·PCB·납땜이 있으면 배선·접지·쇼트·부품 방향·납땜 품질 관련 질문을 포함할 수 있다.
- PLC·제어 관련이면 시퀀스·인터록·입출력 대조·시운전 절차 관련 질문을 포함할 수 있다.
- 각 질문은 한 문장으로 끝낸다.
- 출력은 질문 3줄만. 번호나 기호 없이 한 줄에 질문 하나씩. 다른 설명·인사 금지."""

    raw = _gemini_text(prompt, key, temperature=0.35, max_tokens=512)
    qs = _parse_numbered_lines(raw or "", 3) if raw else []
    weak_hint: list[str] | None = None
    if prior_radar_values and len(prior_radar_values) == len(RADAR_AXES):
        weak_hint = [w["axis"] for w in extract_weak_radar_dimensions(list(prior_radar_values))]
        if not weak_hint:
            weak_hint = None
    if len(qs) >= 3:
        return qs[:3]
    return _fallback_scaffolding_questions(
        body, unit, detected_tools or [], qs, weak_axes_hint=weak_hint
    )


def _fallback_scaffolding_questions(
    content: str,
    ncs_unit: str,
    detected_tools: list,
    partial: list[str] | None = None,
    weak_axes_hint: list[str] | None = None,
) -> list[str]:
    """API 실패 또는 파싱 부족 시 보강."""
    c = content or ""
    lc = c.lower()
    u = (ncs_unit or "").lower()
    pool: list[str] = list(partial or [])

    def add(q: str) -> None:
        if q not in pool:
            pool.append(q)

    if weak_axes_hint:
        for ax in weak_axes_hint[:2]:
            if ax == "안전":
                add(
                    "누적 기록에서 안전 역량이 상대적으로 낮았다. 오늘 실습 전에 전원 차단·LOTO·보호구 확인을 어떤 순서로 수행했는가?"
                )
            elif ax == "제어":
                add(
                    "이전 기록에서 제어 역량이 상대적으로 낮았다. 오늘 시퀀스·인터록·입출력을 어떤 순서로 대조·검증했는가?"
                )
            elif ax == "계측":
                add(
                    "누적 기록에서 계측 역량이 상대적으로 낮았다. 오늘 측정값을 이론·시뮬과 어떻게 대조했고 불일치 시 원인을 어디부터 좁혔는가?"
                )
            elif ax == "설계":
                add(
                    "이전 기록에서 설계 역량이 상대적으로 낮았다. 오늘 회로도·사양과 실제 배선·부품 선정을 어떻게 일치시켰는가?"
                )
            elif ax == "제작":
                add(
                    "누적 기록에서 제작 역량이 상대적으로 낮았다. 오늘 납땜·배선 품질을 어떤 기준으로 점검했는가?"
                )

    if any(k in c for k in ["오실", "oscillo", "파형", "wave"]) or any(
        "오실" in str(d) for d in (detected_tools or [])
    ):
        add(
            "오실로스코프로 관측한 파형의 진폭·주파수·DC 바이어스는 이론값·시뮬값과 어떻게 대조했는가?"
        )
        add("측정 시 노이즈·리플·링잉이 보였다면 원인을 회로의 어느 부분과 연결해 분석했는가?")
    if any(k in c for k in ["브레드", "배선", "회로", "쇼트", "접지", "극성", "납땜", "PCB"]):
        add(
            "회로도와 실제 배선을 대조할 때 오배선·접지·부품 극성 오류를 어떤 순서로 점검했는가?"
        )
        add("쇼트 의심 구간을 좁히기 위해 전원 차단·저항 측정·시각 검사 중 어떤 절차를 우선했는가?")
    if "plc" in lc or "래더" in c or "인터록" in c or "plc" in u:
        add(
            "작성한 래더 논리에서 안전 인터록 조건은 무엇이며, 시운전 시 그 조건이 충족됐는지 어떻게 확인했는가?"
        )
        add("입력·출력 램프 또는 모니터링 값과 현장 동작이 일치하는지 어떻게 대조 검증했는가?")
    if len(pool) < 3:
        add(
            f"[{ncs_unit or '해당 단위'}] 실습 목표 대비 오늘 수행한 핵심 절차와 품질·안전 기준은 무엇이었는가?"
        )
    if len(pool) < 3:
        add("동일 실습을 다시 한다면 측정·점검 순서를 어떻게 바꾸고 싶은가, 그 이유는 무엇인가?")
    if len(pool) < 3:
        add("실습 중 가장 위험했거나 개선이 필요했던 요인 한 가지와, 이를 줄이기 위한 구체적 조치는 무엇인가?")
    out = pool[:3]
    while len(out) < 3:
        out.append("오늘 실습에서 측정·검증한 결과를 근거로, 다음 단계에서 보완할 점은 무엇인가?")
        out = out[:3]
    return out[:3]


def get_reflection_example_sentence(
    content: str,
    detected_tools: list[dict] | list[str] | None,
    ncs_unit: str,
    *,
    api_key: str | None = None,
) -> str:
    """
    전자회로 실습 맥락에 맞는 NCS 수행준거 톤의 성찰 문장 1개(예시) 생성.
    사진 인식 장비를 통합 문맥으로 반영한다.
    """
    key = resolve_google_api_key(api_key)
    tools_str = _detected_tools_to_str(detected_tools)
    unit = (ncs_unit or "").strip() or "(미선택)"
    body = (content or "").strip() or "(학생 입력 없음)"

    prompt = f"""너는 공업고 전자과 교사다. 아래 **통합 문맥**(초안·인식 장비)을 반영해
전자회로 실습에 적합한 **성찰 문장 예시**를 딱 1문장만 작성해라.

형식: NCS 수행준거 스타일로 '~함', '~확인함', '~검토함' 등으로 끝낸다.
내용: 측정·배선·점검 등을 구체적으로 반영하고, 전문 용어를 자연스럽게 쓴다.
인용부호 없이 문장만 출력한다.

[학생 초안]
{body}

[인식 장비]
{tools_str}

[NCS 능력단위]
{unit}"""

    raw = _gemini_text(prompt, key, temperature=0.4, max_tokens=256)
    one = (raw or "").strip().splitlines()
    line = one[0].strip() if one else ""
    line = line.strip().strip('"\'「」')
    if len(line) >= 20:
        return line
    return _fallback_reflection_example(body, unit, detected_tools or [])


def _fallback_reflection_example(content: str, ncs_unit: str, detected_tools: list) -> str:
    if "오실" in content or "파형" in content:
        return (
            "회로도와 실제 브레드보드 배선을 대조하며 오배선 여부를 꼼꼼히 확인하고, 오실로스코프로 파형의 왜곡을 측정하여 회로의 안정성을 검토함."
        )
    if "PLC" in content or "래더" in content:
        return (
            "래더 다이어그램의 인터록 조건을 운전 순서도와 대조하여 검증하고, 시운전 시 입·출력 상태를 단계별로 확인하여 오동작 원인을 점검함."
        )
    return (
        f"{ncs_unit or '전자 실습'} 맥락에서 부품 극성·배선·접지 상태를 순차적으로 점검하고, "
        "측정 결과를 근거로 회로 동작의 적합성을 성찰함."
    )


def generate_teacher_learning_guidance(
    case_records: list[dict],
    *,
    api_key: str | None = None,
) -> str | None:
    """
    레이더 약점 자동 추출 결과를 바탕으로 교사용 지도·비계 문장을 생성.
    case_records: student_label, uid, axis, reason, value, others_avg, scores(선택) 등.
    """
    if not case_records:
        return None
    payload = json.dumps(case_records, ensure_ascii=False, indent=2)
    prompt = f"""당신은 공업고등학교 전기·전자과 실습 지도 교사를 돕는 멘토입니다.
아래는 학생별 실습 성찰 키워드 기반 레이더(설계·제작·계측·제어·안전, 0~100)에서 자동 추출된 '주의 필요' 구간입니다.

데이터:
{payload}

각 사례에 대해 **교사가 다음 실습이나 성찰 활동에서 적용할 수 있는 지도 방안**을 한 문장씩 제안하세요.
- 약점 영역과 상대적으로 강한 영역(others_avg)을 대비하여 구체적으로 서술합니다.
- 예시 형식: "S05 학생은 [제어] 영역 실습은 활발하나 [안전] 영역 점수가 낮습니다. 다음 실습 성찰 시 LOTO(에너지 차단) 절차나 개인보호구(PPE) 확인 여부를 묻는 비계를 설정해 보세요."
- 실무 키워드(LOTO, PPE, 비계, 인터록, 접지, 쇼트, 파형 등)를 상황에 맞게 포함할 수 있습니다.
- 한국어로만 출력합니다. 서론·요약 없이 각 사례별로 한 문단 또는 번호 목록으로 작성합니다."""

    return _gemini_text(prompt, api_key, temperature=0.4, max_tokens=2048)
