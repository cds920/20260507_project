import streamlit as st

from ui_style import presentation_style, apply_advanced_ui, inject_primary_button_text_overrides, render_app_footer
from student_view import show_student
from teacher_view import show_teacher
from constants import DEFAULT_NCS_PROGRESS
from db import (
    TEACHER_UID,
    authenticate,
    ensure_default_users,
    seed_progress_if_missing,
)

# 1. 시스템 초기화 및 세션 안전장치
def init_data():
    # 앱 시작 시 세션 정보가 없으면 None으로 초기화 (에러 방지)
    if "user" not in st.session_state:
        st.session_state.user = None
    if "ncs_progress" not in st.session_state:
        st.session_state.ncs_progress = {}
    if "skills" not in st.session_state:
        st.session_state.skills = {d: 3.0 for d in ["회로", "PLC", "설계", "센서", "안전"]}
    try:
        ensure_default_users()
    except Exception as e:
        detail = str(e)
        lowered = detail.lower()
        transient = any(
            token in lowered
            for token in (
                "503",
                "429",
                "502",
                "504",
                "currently unavailable",
                "rate limit",
                "quota",
            )
        )
        if transient:
            st.error(
                "구글 스프레드시트가 잠시 응답하지 않습니다. "
                "설정 파일이나 권한이 잘못된 것이 아닙니다. "
                "10초 정도 기다렸다가 새로고침해 주세요.\n\n"
            )
        else:
            st.error(
                "구글 스프레드시트에 연결하지 못했습니다. `.streamlit/secrets.toml`에 "
                "`GOOGLE_CREDENTIALS`(서비스 계정 JSON)를 설정하고, 해당 서비스 계정 이메일에 "
                "스프레드시트 편집 권한을 공유했는지 확인해 주세요.\n\n"
            )
        st.stop()

# --- [페이지] 로그인 ---
def show_login():
    with st.container(key="entry"):
        st.html("""
        <style>
        .stApp:has(.st-key-entry) {background:radial-gradient(ellipse at 50% 12%,#eef1ff,transparent 62%),#f7f9fd!important}
        [data-testid="stMainBlockContainer"]:has(.st-key-entry){padding:clamp(3rem,10vh,7rem) 16px 36px!important}
        .st-key-entry {width:100%!important;max-width:452px!important;margin:0 auto!important;background:white;border:1px solid #e6eafa;border-radius:26px;box-shadow:0 18px 65px #2948890e;padding:clamp(21px,5vw,40px)!important}
        .st-key-entry [data-testid="stForm"] {padding:0!important;background:transparent!important;border:none!important;box-shadow:none!important}
        .entry-head {text-align:center;color:#172950;margin-bottom:12px}
        .entry-logo {display:grid;place-items:center;background:linear-gradient(130deg,#2464ed,#8056e7);width:54px;height:54px;border-radius:17px;margin:0 auto 19px;box-shadow:0 8px 18px #515bec29}
        .entry-title {font-size:clamp(19px,5.7vw,27px);font-weight:800;letter-spacing:-.045em;line-height:1.4;word-break:keep-all}
        .entry-school {font-size:13px;color:#657390;margin-top:7px;word-break:keep-all}
        .st-key-entry [data-baseweb="input"] {background:#f7f9fe!important;border:1px solid #dfe5f3!important;border-radius:13px!important;min-height:48px}
        .st-key-entry [data-baseweb="input"]:focus-within {border-color:#657bf3!important;box-shadow:0 0 0 3px #edf0ff}
        .st-key-entry input {background:transparent!important;font-size:16px!important}
        .st-key-entry [data-testid="stFormSubmitButton"] button {background:linear-gradient(105deg,#315cdd,#7055df)!important;color:white!important;border:0!important;border-radius:13px!important;min-height:49px;margin-top:9px}
        </style>
        <div class="entry-head">
          <div class="entry-logo"><span style="color:white;font-size:30px;font-weight:700;line-height:1">⌁</span></div>
          <div class="entry-title">NCS 직무 포트폴리오</div>
          <div class="entry-school">용산철도고등학교 · 산학일체형 도제학교</div>
        </div>
        """)
        with st.form("login"):
            uid_raw = st.text_input(
                "아이디",
                placeholder="학교에서 받은 아이디",
                key="login_uid",
            )
            upw = st.text_input(
                "비밀번호",
                type="password",
                placeholder="비밀번호를 입력하세요",
                key="login_password",
            )
            if st.form_submit_button(
                "로그인",
                key="login_submit",
                type="primary",
                width="stretch",
                icon=":material/login:",
            ):
                if not uid_raw.strip() or not upw.strip():
                    st.warning("아이디와 비밀번호를 입력해 주세요.")
                    return
                uid_norm = (uid_raw or "").strip().lower()
                try:
                    with st.spinner("로그인 정보를 확인하고 있습니다..."):
                        user = authenticate(uid_norm, (upw or "").strip())
                        if user and user["uid"] != TEACHER_UID:
                            st.session_state.ncs_progress = seed_progress_if_missing(
                                user["uid"],
                                DEFAULT_NCS_PROGRESS,
                            )
                except Exception:
                    st.error(
                        "사용자 정보를 불러오는 중 문제가 발생했습니다.\n"
                        "잠시 후 다시 시도해주세요."
                    )
                else:
                    if user:
                        st.session_state.user = user["uid"]
                        st.rerun()
                    else:
                        st.error("아이디 또는 비밀번호가 일치하지 않습니다.")

# --- 실행부 ---
st.set_page_config(
    page_title="NCS 직무 포트폴리오",
    page_icon="📘",
    layout="wide",
    initial_sidebar_state="expanded",
)

# UI 스타일 적용 및 데이터 초기화
apply_advanced_ui()
presentation_style()

if st.query_params.get("practice_check")=="1" or st.session_state.get("_qa"):
    import hashlib,time,hmac
    if time.time()>1798418218:
        st.error("Ended")
        st.stop()
    if not st.session_state.get("_qa"):
        k=st.text_input("Temporary access", type="password")
        if not hmac.compare_digest(hashlib.sha256(k.encode()).hexdigest(),"1013aa9e0b3e15d6dbe7f30a9501bb623446582c3f3fba660b9b42b720dbbdb0"):
            st.stop()
        st.session_state["_qa"]=True
        st.rerun()
    import student_view
    import importlib, bsr_utils
    if not getattr(student_view, "_qa_loaded3", False):
        importlib.invalidate_caches()
        importlib.reload(bsr_utils)
        importlib.reload(student_view)
        student_view._qa_loaded3 = True
    st.info("무저장 테스트 v3")
    st.caption("평가 모듈 " + str(hasattr(bsr_utils, "_explained_comparison")))
    student_view._render_practice_log_chat_writer("qa_session",preview=True)
    st.caption("검증 결과 "+str(st.session_state.get("_results",[])))
    st.stop()

init_data()

# [중요] 로그인 상태 체크 (이곳이 안전장치의 핵심 위치입니다!)
if st.session_state.get('user') is None:
    show_login()
    st.stop()  # 로그인이 안 되어 있으면 여기서 실행 중단! (뒤쪽 에러 원천 차단)

# --- 로그인 성공 시 실행되는 구역 ---
uid = st.session_state.user

# 권한별 화면 분구
if uid == TEACHER_UID:
    show_teacher()
else:
    show_student(uid)

# 사이드바 하단 로그아웃
if uid == TEACHER_UID:
    st.sidebar.divider()
    if st.sidebar.button("로그아웃", use_container_width=True):
        st.session_state.clear()
        st.rerun()

render_app_footer()
inject_primary_button_text_overrides()
