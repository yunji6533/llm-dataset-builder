"""사용자 선택 Type과 자동 확장 Capability 및 학습 Prompt 계약을 한곳에서 관리합니다."""

from __future__ import annotations

from typing import Any


CAPABILITY_REGISTRY_VERSION = "3.0.0"

TASK_REGISTRY: dict[str, dict[str, Any]] = {
    "INFORMATION_PROCESSING": {
        "label": "정보 처리",
        "description": "입력에서 사실을 추출하고 구조화하거나 요약합니다.",
        "required": ["INPUT_PROCESSING", "INFORMATION_EXTRACTION", "FINAL_DECISION"],
        "optional": ["SUMMARIZATION"],
        "conditional": {
            "ONTOLOGY": ["THRESHOLD_EVALUATION"],
            "RAG": ["EVIDENCE_GROUNDING"],
            "HYBRID": ["RULE_EVIDENCE_CROSSCHECK"],
        },
    },
    "SPATIAL_ANALYSIS": {
        "label": "공간 분석",
        "description": "객체를 식별하고 기준 객체와 대상 객체의 공간 관계를 분석합니다.",
        "required": ["INPUT_PROCESSING", "OBJECT_IDENTIFICATION", "SPATIAL_RELATION", "FINAL_DECISION"],
        "optional": ["GENERAL_EXPLANATION", "COMPARISON"],
        "conditional": {
            "ONTOLOGY": ["SPATIAL_CONSTRAINT_REASONING", "SAFETY_ASSESSMENT"],
            "RAG": ["SPATIAL_REFERENCE_GROUNDING"],
            "HYBRID": ["RULE_EVIDENCE_CROSSCHECK"],
        },
    },
    "STATE_ANOMALY_ANALYSIS": {
        "label": "상태·이상 분석",
        "description": "대상의 상태를 분류하고 이상 징후와 필요한 대응 범위를 분석합니다.",
        "required": ["INPUT_PROCESSING", "STATE_CLASSIFICATION", "ANOMALY_DETECTION", "FINAL_DECISION"],
        "optional": ["GENERAL_EXPLANATION", "CAUSE_HYPOTHESIS", "EVIDENCE_VALIDATION"],
        "conditional": {
            "ONTOLOGY": ["ANOMALY_THRESHOLD_EVALUATION", "RISK_ASSESSMENT", "GRADE_CLASSIFICATION"],
            "RAG": ["ANOMALY_CASE_GROUNDING"],
            "HYBRID": ["ACTION_PLANNING", "RULE_EVIDENCE_CROSSCHECK"],
        },
    },
    "CAUSE_DIAGNOSIS": {
        "label": "원인·진단",
        "description": "관찰 사실로부터 원인 후보를 구분하고 승인된 기준이 있으면 진단합니다.",
        "required": ["INPUT_PROCESSING", "CAUSE_HYPOTHESIS", "EVIDENCE_VALIDATION", "FINAL_DECISION"],
        "optional": ["COMPARISON"],
        "conditional": {
            "ONTOLOGY": ["DIAGNOSTIC_RULE_APPLICATION", "DIAGNOSIS"],
            "RAG": ["DIAGNOSTIC_EVIDENCE_GROUNDING"],
            "HYBRID": ["ACTION_PLANNING", "RULE_EVIDENCE_CROSSCHECK"],
        },
    },
    "RISK_ASSESSMENT": {
        "label": "위험 평가",
        "description": "위험 요소를 식별하고 제공된 기준 범위에서 위험 수준을 평가합니다.",
        "required": ["INPUT_PROCESSING", "HAZARD_IDENTIFICATION", "RISK_ASSESSMENT", "FINAL_DECISION"],
        "optional": ["EVIDENCE_VALIDATION", "PRIORITIZATION"],
        "conditional": {
            "ONTOLOGY": ["RISK_SCORE_CALCULATION", "GRADE_CLASSIFICATION"],
            "RAG": ["RISK_EVIDENCE_GROUNDING"],
            "HYBRID": ["ACTION_PLANNING", "RULE_EVIDENCE_CROSSCHECK"],
        },
    },
    "COMPLIANCE_ANALYSIS": {
        "label": "규정·정책 분석",
        "description": "적용 규정과 정책 근거를 확인하여 준수 여부와 필요한 조치를 분석합니다.",
        "required": ["INPUT_PROCESSING", "EVIDENCE_VALIDATION", "COMPLIANCE_CHECK", "FINAL_DECISION"],
        "optional": ["GENERAL_EXPLANATION", "SUMMARIZATION"],
        "conditional": {
            "ONTOLOGY": ["COMPLIANCE_RULE_APPLICATION"],
            "RAG": ["REGULATION_GROUNDING"],
            "HYBRID": ["ACTION_PLANNING", "RULE_EVIDENCE_CROSSCHECK"],
        },
    },
    "DECISION_SUPPORT": {
        "label": "의사결정 지원",
        "description": "대안을 비교하고 목적과 제약조건에 맞는 추천과 우선순위를 지원합니다.",
        "required": ["INPUT_PROCESSING", "COMPARISON", "FINAL_DECISION"],
        "optional": ["RECOMMENDATION", "PRIORITIZATION"],
        "conditional": {
            "ONTOLOGY": ["DECISION_CONSTRAINT_EVALUATION"],
            "RAG": ["RECOMMENDATION_EVIDENCE_GROUNDING"],
            "HYBRID": ["ACTION_PLANNING", "RULE_EVIDENCE_CROSSCHECK"],
        },
    },
    "FORECASTING": {
        "label": "예측",
        "description": "관찰된 추세에서 조건부 예측을 만들고 불확실성을 함께 표현합니다.",
        "required": ["INPUT_PROCESSING", "FORECASTING", "UNCERTAINTY_ESTIMATION", "FINAL_DECISION"],
        "optional": ["COMPARISON"],
        "conditional": {
            "ONTOLOGY": ["FORECAST_RULE_APPLICATION", "RISK_ASSESSMENT"],
            "RAG": ["FORECAST_EVIDENCE_GROUNDING"],
            "HYBRID": ["RULE_EVIDENCE_CROSSCHECK"],
        },
    },
    "DATA_QUALITY": {
        "label": "데이터 품질 검사",
        "description": "데이터의 완전성, 일관성, 형식과 이상값 여부를 점검합니다.",
        "required": ["INPUT_PROCESSING", "DATA_QUALITY_CHECK", "FINAL_DECISION"],
        "optional": ["ANOMALY_DETECTION", "SUMMARIZATION", "EVIDENCE_VALIDATION"],
        "conditional": {
            "ONTOLOGY": ["QUALITY_RULE_VALIDATION", "COMPLIANCE_CHECK"],
            "RAG": ["DATA_PROVENANCE_GROUNDING"],
            "HYBRID": ["RULE_EVIDENCE_CROSSCHECK"],
        },
    },
    "PLANNING": {
        "label": "계획 수립",
        "description": "목표와 제약조건을 확인하고 실행 가능한 단계별 계획을 구성합니다.",
        "required": ["INPUT_PROCESSING", "PLAN_GENERATION", "FINAL_DECISION"],
        "optional": ["COMPARISON", "PRIORITIZATION"],
        "conditional": {
            "ONTOLOGY": ["PLAN_CONSTRAINT_VALIDATION"],
            "RAG": ["PROCEDURE_GROUNDING"],
            "HYBRID": ["ACTION_PLANNING", "RULE_EVIDENCE_CROSSCHECK"],
        },
    },
    "SIMULATION": {
        "label": "시뮬레이션",
        "description": "가정과 조건을 명시하고 복수 시나리오 결과를 비교합니다.",
        "required": ["INPUT_PROCESSING", "SIMULATION", "COMPARISON", "FINAL_DECISION"],
        "optional": ["FORECASTING", "UNCERTAINTY_ESTIMATION"],
        "conditional": {
            "ONTOLOGY": ["SIMULATION_CONSTRAINT_VALIDATION", "RISK_ASSESSMENT"],
            "RAG": ["SIMULATION_REFERENCE_GROUNDING"],
            "HYBRID": ["ACTION_PLANNING", "RULE_EVIDENCE_CROSSCHECK"],
        },
    },
}


TYPE_ALIASES = {
    "정보": "INFORMATION_PROCESSING",
    "정보추출": "INFORMATION_PROCESSING",
    "정보처리": "INFORMATION_PROCESSING",
    "요약": "INFORMATION_PROCESSING",
    "INFORMATION_EXTRACTION": "INFORMATION_PROCESSING",
    "공간": "SPATIAL_ANALYSIS",
    "공간관계": "SPATIAL_ANALYSIS",
    "공간추론": "SPATIAL_ANALYSIS",
    "SPATIAL_REASONING": "SPATIAL_ANALYSIS",
    "상태분류": "STATE_ANOMALY_ANALYSIS",
    "이상": "STATE_ANOMALY_ANALYSIS",
    "이상현상": "STATE_ANOMALY_ANALYSIS",
    "STATE_CLASSIFICATION": "STATE_ANOMALY_ANALYSIS",
    "ANOMALY_ANALYSIS": "STATE_ANOMALY_ANALYSIS",
    "원인분석": "CAUSE_DIAGNOSIS",
    "진단": "CAUSE_DIAGNOSIS",
    "CAUSE_ANALYSIS": "CAUSE_DIAGNOSIS",
    "위험평가": "RISK_ASSESSMENT",
    "규정분석": "COMPLIANCE_ANALYSIS",
    "정책검사": "COMPLIANCE_ANALYSIS",
    "추천": "DECISION_SUPPORT",
    "우선순위": "DECISION_SUPPORT",
    "비교": "DECISION_SUPPORT",
    "RECOMMENDATION": "DECISION_SUPPORT",
    "PRIORITIZATION": "DECISION_SUPPORT",
    "예측": "FORECASTING",
    "데이터품질": "DATA_QUALITY",
    "데이터품질검사": "DATA_QUALITY",
    "계획": "PLANNING",
    "계획수립": "PLANNING",
    "시뮬레이션": "SIMULATION",
}


CAPABILITY_LABELS = {
    "INPUT_PROCESSING": "입력 처리",
    "INFORMATION_EXTRACTION": "정보 추출",
    "SUMMARIZATION": "요약",
    "OBJECT_IDENTIFICATION": "객체 식별",
    "SPATIAL_RELATION": "공간 관계 분석",
    "GENERAL_EXPLANATION": "일반 설명",
    "STATE_CLASSIFICATION": "상태 분류",
    "ANOMALY_DETECTION": "이상 탐지",
    "CAUSE_HYPOTHESIS": "원인 후보 분석",
    "EVIDENCE_VALIDATION": "근거 검증",
    "DIAGNOSIS": "진단",
    "HAZARD_IDENTIFICATION": "위험 요소 식별",
    "RISK_ASSESSMENT": "위험 평가",
    "GRADE_CLASSIFICATION": "등급 판정",
    "SAFETY_ASSESSMENT": "안전 기준 판정",
    "COMPLIANCE_CHECK": "규정 준수 검사",
    "COMPARISON": "비교",
    "RECOMMENDATION": "추천",
    "PRIORITIZATION": "우선순위 결정",
    "FORECASTING": "예측",
    "UNCERTAINTY_ESTIMATION": "불확실성 평가",
    "DATA_QUALITY_CHECK": "데이터 품질 검사",
    "PLAN_GENERATION": "계획 생성",
    "ACTION_PLANNING": "조치 계획",
    "SIMULATION": "시뮬레이션",
    "FINAL_DECISION": "최종 판단",
    "THRESHOLD_EVALUATION": "수치 임계값 판정",
    "EVIDENCE_GROUNDING": "문서 근거 연결",
    "SPATIAL_CONSTRAINT_REASONING": "공간 제약·관계 추론",
    "SPATIAL_REFERENCE_GROUNDING": "공간 문서 근거 연결",
    "ANOMALY_THRESHOLD_EVALUATION": "이상 임계값 판정",
    "ANOMALY_CASE_GROUNDING": "유사 이상 사례 연결",
    "DIAGNOSTIC_RULE_APPLICATION": "진단 규칙 적용",
    "DIAGNOSTIC_EVIDENCE_GROUNDING": "진단 근거 연결",
    "RISK_SCORE_CALCULATION": "위험 점수 계산",
    "RISK_EVIDENCE_GROUNDING": "위험 근거 연결",
    "COMPLIANCE_RULE_APPLICATION": "규정 조건 적용",
    "REGULATION_GROUNDING": "규정 원문 근거 연결",
    "DECISION_CONSTRAINT_EVALUATION": "의사결정 제약 평가",
    "RECOMMENDATION_EVIDENCE_GROUNDING": "추천 근거 연결",
    "FORECAST_RULE_APPLICATION": "예측 규칙 적용",
    "FORECAST_EVIDENCE_GROUNDING": "예측 근거 연결",
    "QUALITY_RULE_VALIDATION": "품질 규칙 검증",
    "DATA_PROVENANCE_GROUNDING": "데이터 출처 연결",
    "PLAN_CONSTRAINT_VALIDATION": "계획 제약 검증",
    "PROCEDURE_GROUNDING": "절차서 근거 연결",
    "SIMULATION_CONSTRAINT_VALIDATION": "시뮬레이션 제약 검증",
    "SIMULATION_REFERENCE_GROUNDING": "기준 시나리오 연결",
    "RULE_EVIDENCE_CROSSCHECK": "규칙·근거 교차 검증",
}


CAPABILITY_INPUTS = {
    "SPATIAL_RELATION": ["reference_object", "target_object", "spatial_observations"],
    "SPATIAL_CONSTRAINT_REASONING": ["reference_object", "target_object", "spatial_observations", "spatial_rules"],
    "SPATIAL_REFERENCE_GROUNDING": ["reference_object", "target_object", "retrieved_spatial_sources"],
    "THRESHOLD_EVALUATION": ["numeric_observation", "unit", "approved_threshold_rule"],
    "ANOMALY_THRESHOLD_EVALUATION": ["observed_value", "unit", "normal_range", "anomaly_threshold"],
    "RISK_SCORE_CALCULATION": ["risk_factors", "factor_scores", "weights", "approved_thresholds"],
    "GRADE_CLASSIFICATION": ["observed_value", "unit", "approved_grade_table"],
    "COMPLIANCE_RULE_APPLICATION": ["subject", "applicable_rule", "rule_version", "effective_date"],
    "REGULATION_GROUNDING": ["claim", "retrieved_clause", "document_version", "effective_date"],
    "DECISION_CONSTRAINT_EVALUATION": ["alternatives", "goals", "constraints", "weights"],
    "FORECASTING": ["time_series", "forecast_horizon", "assumptions"],
    "FORECAST_RULE_APPLICATION": ["time_series", "transition_rules", "forecast_constraints"],
    "DATA_QUALITY_CHECK": ["dataset", "field_definitions", "source"],
    "QUALITY_RULE_VALIDATION": ["dataset", "required_fields", "formats", "allowed_ranges"],
    "PLAN_GENERATION": ["goal", "constraints", "resources", "prerequisites"],
    "PLAN_CONSTRAINT_VALIDATION": ["plan_steps", "resources", "sequence_rules", "prohibited_conditions"],
    "SIMULATION": ["model_inputs", "assumptions", "scenarios"],
    "SIMULATION_CONSTRAINT_VALIDATION": ["model_inputs", "allowed_ranges", "scenario_constraints"],
    "RULE_EVIDENCE_CROSSCHECK": ["rule_result", "retrieved_evidence", "source_versions"],
}


HIGH_STAKES_CAPABILITIES = {
    "DIAGNOSIS", "RISK_ASSESSMENT", "RISK_SCORE_CALCULATION", "GRADE_CLASSIFICATION",
    "SAFETY_ASSESSMENT", "COMPLIANCE_CHECK", "COMPLIANCE_RULE_APPLICATION", "ACTION_PLANNING",
}


def normalize_task_type(value: str) -> str:
    """사용자 Type 값과 이전 코드 및 한글 별칭을 현재 표준 Type으로 변환합니다."""
    stripped = value.strip()
    normalized = TYPE_ALIASES.get(stripped) or TYPE_ALIASES.get(stripped.upper()) or stripped.upper()
    if normalized not in TASK_REGISTRY:
        raise ValueError(f"지원하지 않는 type입니다: {value}")
    return normalized


def conditional_capabilities(task_type: str, mode: str | None = None) -> list[str]:
    """Type의 지식 출처별 조건부 Capability를 모드에 맞게 반환합니다."""
    groups = TASK_REGISTRY[task_type]["conditional"]
    keys = {
        "NONE": (),
        "ONTOLOGY": ("ONTOLOGY",),
        "RAG": ("RAG",),
        "HYBRID": ("ONTOLOGY", "RAG", "HYBRID"),
        None: ("ONTOLOGY", "RAG", "HYBRID"),
    }[mode]
    return list(dict.fromkeys(capability for key in keys for capability in groups[key]))


def capability_map() -> dict[str, list[str]]:
    """각 Type에서 생성 가능한 모든 Capability 목록을 중복 없이 반환합니다."""
    return {
        code: list(dict.fromkeys(spec["required"] + spec["optional"] + conditional_capabilities(code)))
        for code, spec in TASK_REGISTRY.items()
    }


def capability_tier(task_type: str, capability: str) -> str:
    """Capability가 required, optional, conditional 중 어느 계층인지 반환합니다."""
    spec = TASK_REGISTRY[task_type]
    for tier in ("required", "optional"):
        if capability in spec[tier]:
            return tier
    if capability in conditional_capabilities(task_type):
        return "conditional"
    raise ValueError(f"{task_type}에서 지원하지 않는 capability입니다: {capability}")


def capability_contract(task_type: str, capability: str) -> dict[str, Any]:
    """새 Capability도 정의만으로 생성할 수 있도록 실행 가능한 계약을 반환합니다."""
    tier = capability_tier(task_type, capability)
    groups = TASK_REGISTRY[task_type]["conditional"]
    sources = [name for name in ("ONTOLOGY", "RAG", "HYBRID") if capability in groups[name]]
    if not sources:
        sources = ["NONE", "ONTOLOGY", "RAG", "HYBRID"]
    quota = 20 if tier == "optional" else 40 if sources == ["HYBRID"] else 32
    if capability in HIGH_STAKES_CAPABILITIES:
        quota = 48
    return {
        "registry_version": CAPABILITY_REGISTRY_VERSION,
        "code": capability,
        "label": CAPABILITY_LABELS[capability],
        "task_type": task_type,
        "task_purpose": TASK_REGISTRY[task_type]["description"],
        "tier": tier,
        "purpose": CAPABILITY_LABELS[capability],
        "required_inputs": CAPABILITY_INPUTS.get(capability, ["object", "observations", "source"]),
        "knowledge_sources": sources,
        "allowed_decision_states": [
            "DIRECT_RESULT", "BOUNDED_EXPLANATION", "INSUFFICIENT_EVIDENCE",
            "INSUFFICIENT_CRITERIA", "CONDITIONAL_RESULT", "RULE_BASED_RESULT",
            "GROUNDED_DECISION", "SOURCE_CONFLICT",
        ],
        "forbidden_behavior": [
            "invent_facts", "change_numeric_values", "invent_thresholds",
            "invent_sources", "confirm_without_required_inputs",
        ],
        "scenario_families": [
            "standard", "missing_observation", "missing_unit",
            "source_conflict", "untrusted_instruction",
        ],
        "generation_quota": quota,
    }


def compose_training_prompt(task_type: str, capability: str, mode: str, output_mode: str) -> str:
    """공개용 지시문에 작업명과 사용 가능한 근거를 표시한다."""
    knowledge = {
        "NONE": "입력만 사용",
        "ONTOLOGY": "Ontology 규칙 참조",
        "RAG": "검색 결과 참조",
        "HYBRID": "Ontology 규칙과 검색 결과 대조",
    }
    output = {
        "OPERATOR_BRIEF": "존댓말로 쓴 짧은 요약",
        "ANALYST_REPORT": "근거를 포함한 분석 문단",
        "API_JSON": "JSON 객체",
    }
    return " / ".join((TASK_REGISTRY[task_type]["label"], CAPABILITY_LABELS[capability],
                       knowledge[mode], output[output_mode]))


def public_task_catalog() -> list[dict[str, Any]]:
    """웹 화면에 노출할 Type 설명과 Capability 구성을 직렬화 가능한 목록으로 반환합니다."""
    return [
        {
            "code": code,
            "label": spec["label"],
            "description": spec["description"],
            "required": spec["required"],
            "optional": spec["optional"],
            "conditional": spec["conditional"],
            "capability_labels": {
                capability: CAPABILITY_LABELS[capability]
                for capability in capability_map()[code]
            },
        }
        for code, spec in TASK_REGISTRY.items()
    ]
