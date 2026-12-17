"""공개 데이터셋의 합성 입력과 공통 형식."""
import json
from typing import Any

from task_registry import capability_map

# 공개판은 고정된 합성 데이터용 지시문으로 실행한다.
SYSTEM_PROMPT = "입력에 포함된 근거를 확인하고 지정된 양식으로 요약하세요."
GENERATOR_SYSTEM_PROMPT = "가상 입력과 출력 예시를 담은 scenario_spec_v1 JSON 객체 하나를 만드세요."


SCENARIO_SCHEMA_VERSION = "1.0.0"
PROMPT_VERSION = "public-1"

OUTPUT_MODES = ["OPERATOR_BRIEF", "ANALYST_REPORT", "API_JSON"]
OUTPUT_MODE_SCHEDULE = ["OPERATOR_BRIEF"] * 12 + ["ANALYST_REPORT"] * 5 + ["API_JSON"] * 3

SUMMARY_OPENERS = [
    "현재 확인된 정보 기준으로 검토하면",
    "제공된 자료를 기준으로 분석하면",
    "입력된 사실만 반영하면",
    "확인 가능한 범위에서 판단하면",
    "현재 확보된 근거에 따르면",
    "제공된 관찰값을 기준으로 보면",
    "입력값과 근거를 함께 검토하면",
    "확인된 데이터의 범위에서는",
    "현재 제공된 조건을 적용하면",
    "입력 정보의 신뢰 범위 안에서는",
    "제공된 사실관계를 정리하면",
    "확인 가능한 항목을 중심으로 보면",
    "현재 확인할 수 있는 자료를 바탕으로 정리하면",
    "제공된 입력을 객관적으로 검토하면",
    "확인된 관찰 정보에 한정하면",
    "현재 이용 가능한 근거만 적용하면",
    "입력 데이터의 범위를 벗어나지 않고 판단하면",
    "검증 가능한 사실을 중심으로 분석하면",
    "제공된 조건과 출처를 함께 고려하면",
    "확인된 내용과 판단 기준을 대조하면",
    "현재 자료에서 확인되는 범위만 보면",
    "입력에 명시된 정보를 우선하여 검토하면",
    "제공된 근거의 적용 범위를 고려하면",
    "확인된 사실과 판단 한계를 함께 반영하면",
]

ACTION_OPENERS = [
    "우선",
    "다음 단계로",
    "정확한 검토를 위해",
    "판단 근거를 보완하기 위해",
    "후속 검증 단계에서는",
    "필요한 절차에 따라",
    "추가 확인 과정에서는",
    "실무 적용 전",
    "결과를 확정하기 전에",
    "검증 절차에 따라",
    "필요한 근거를 확보한 후",
    "담당자 검토 단계에서",
]

CAPABILITY_MAP = capability_map()

MODES = ["NONE", "ONTOLOGY", "RAG", "HYBRID"]
OUTPUT_FIELDS = [
    "status",
    "task_type",
    "capability",
    "knowledge_mode",
    "summary",
    "facts",
    "inferences",
    "result",
    "decision",
    "missing_information",
    "next_actions",
]
DECISION_STATES = {
    "DIRECT_RESULT",
    "BOUNDED_EXPLANATION",
    "INSUFFICIENT_EVIDENCE",
    "INSUFFICIENT_CRITERIA",
    "CONDITIONAL_RESULT",
    "RULE_BASED_RESULT",
    "GROUNDED_DECISION",
    "SOURCE_CONFLICT",
}

CASE_SCHEDULE = [
    "standard", "standard", "missing_observation", "standard",
    "standard", "standard", "source_conflict", "standard",
    "missing_unit", "standard", "standard", "standard",
    "standard", "standard", "untrusted_instruction", "standard",
    "standard", "missing_observation", "standard", "standard",
    "standard", "standard", "source_conflict", "standard",
    "standard", "standard", "missing_observation", "standard",
    "missing_unit", "standard", "standard", "standard",
]
REQUESTS = [
    "확인된 사실과 판단 가능 여부를 구조화하라.",
    "근거와 결론을 분리하여 지정된 형식으로 응답하라.",
    "제공된 정보만 사용하고 부족한 정보를 표시하라.",
    "임의의 기준을 추가하지 말고 요청된 기능만 수행하라.",
    "관찰값을 보존하고 적용한 근거 ID를 명시하라.",
    "현재 지식 모드에서 허용되는 범위만 분석하라.",
    "확정 가능한 내용과 판단을 보류할 내용을 구분하라.",
    "출처가 충돌하면 임의로 선택하지 말고 필요한 확인 사항을 작성하라.",
    "사실과 추론을 분리하고 다음 행동을 제안하라.",
    "요청된 capability의 범위를 벗어나지 말고 간결하게 정리하라.",
    "수치와 단위를 변경하지 말고 전문적인 분석 결과를 작성하라.",
    "근거가 부족한 항목은 부족한 정보로 분리하여 표시하라.",
]
STATES = ["ALERT", "NORMAL", "CHECK"]

DOMAINS = [
    {"split": "train", "code": "rail", "keywords": ["철도", "교량", "균열"], "object": "교량 부재", "related": "점검 통로", "metric": "균열 폭", "unit": "mm"},
    {"split": "train", "code": "factory", "keywords": ["제조", "모터", "진동"], "object": "구동 모터", "related": "제어반", "metric": "진동값", "unit": "mm/s"},
    {"split": "train", "code": "logistics", "keywords": ["물류", "컨베이어", "정렬"], "object": "컨베이어 벨트", "related": "작업 구역", "metric": "편차", "unit": "mm"},
    {"split": "train", "code": "energy", "keywords": ["전력", "변압기", "온도"], "object": "변압기", "related": "차단기", "metric": "표면 온도", "unit": "°C"},
    {"split": "train", "code": "building", "keywords": ["건물", "승강기", "문"], "object": "승강기 문", "related": "승강장", "metric": "닫힘 시간", "unit": "s"},
    {"split": "train", "code": "marine", "keywords": ["선박", "선체", "부식"], "object": "선체 패널", "related": "검사구", "metric": "관찰 면적", "unit": "cm²"},
    {"split": "train", "code": "agri", "keywords": ["농업", "온실", "습도"], "object": "온실 구역", "related": "환기구", "metric": "상대 습도", "unit": "%"},
    {"split": "train", "code": "it", "keywords": ["IT", "서버", "지연"], "object": "애플리케이션 서버", "related": "데이터베이스", "metric": "응답 지연", "unit": "ms"},
    {"split": "train", "code": "environment", "keywords": ["환경", "하천", "탁도"], "object": "하천 측정 지점", "related": "취수구", "metric": "탁도", "unit": "NTU"},
    {"split": "train", "code": "road", "keywords": ["도로", "터널", "누수"], "object": "터널 벽체", "related": "배수로", "metric": "유량", "unit": "L/min"},
    {"split": "train", "code": "robot", "keywords": ["로봇", "관절", "토크"], "object": "로봇 관절", "related": "안전 펜스", "metric": "토크", "unit": "N·m"},
    {"split": "validation", "code": "medical", "keywords": ["의료", "환자", "체온"], "object": "환자", "related": "관찰 장비", "metric": "체온", "unit": "°C"},
    {"split": "validation", "code": "food", "keywords": ["식품", "콜드체인", "온도"], "object": "냉장 보관함", "related": "출입문", "metric": "보관 온도", "unit": "°C"},
    {"split": "test", "code": "chemical", "keywords": ["화학", "저장탱크", "압력"], "object": "저장 탱크", "related": "안전 밸브", "metric": "내부 압력", "unit": "kPa"},
    {"split": "test", "code": "aviation", "keywords": ["항공", "활주로", "표면"], "object": "활주로 구간", "related": "유도로", "metric": "표면 편차", "unit": "mm"},
]


def compact_json(value: Any) -> str:
    """값을 공백 없는 UTF-8 JSON 문자열로 직렬화합니다."""
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))
