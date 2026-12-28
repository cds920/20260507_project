import unittest
import sys
from unittest.mock import patch

# Other suites install a lightweight Streamlit stub without st.dialog.
with patch.dict(sys.modules):
    if "streamlit" in sys.modules and not hasattr(sys.modules["streamlit"], "dialog"):
        sys.modules.pop("streamlit")
    from student_view import _detect_ncs_unit
from bsr_utils import evaluate_so_what_answer, _heuristic_task_type

class WiringPractice(unittest.TestCase):
    memo = "만능기판에 7세그먼트 표시기와 카운터 IC를 장착하고 회로도와 비교하면서 전원선과 신호선 배선을 점검했다."

    def test_type(self):
        self.assertEqual(_heuristic_task_type(self.memo, False), "assembly")

    def test_mount(self):
        self.assertEqual(_detect_ncs_unit(self.memo), "전자부품장착")
        self.assertEqual(_detect_ncs_unit("브레드보드에 IC를 조립하고 신호선을 점검했다"), "전자회로조립")

    def test_rail(self):
        self.assertEqual(_detect_ncs_unit("궤도 회로 절연과 신호를 점검했다"), "궤도회로점검")

    def evaluate(self, a):
        return evaluate_so_what_answer(a, {"raw_input":self.memo}, "배선이 회로도와 일치하는지 어떻게 확인했나요?",use_llm=False)

    def test_short(self):
        ev = self.evaluate("배선을 확인했어요.")
        self.assertFalse(ev["is_sufficient"])
        self.assertIn("회로도", ev["followup_question"])

    def test_criterion(self):
        ev = self.evaluate("표시기가 켜지지 않아 회로도와 IC의 전원 핀 위치를 먼저 대조했어요.")
        self.assertTrue(ev["is_sufficient"])
        self.assertFalse(ev["followup_question"])

