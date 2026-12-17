"""동일한 판단 결과를 담당자용 요약과 분석 보고서로 표현한다."""
from typing import Any


RESULT_LABELS = {
    "STRUCTURED_INPUT": "입력 정보가 구조화된 상태",
    "EXPLANATION_AVAILABLE": "확인된 사실을 설명할 수 있는 상태",
    "CAUSE_CANDIDATES_AVAILABLE": "원인 후보를 검토할 수 있는 상태",
    "REVIEW_REQUIRED": "추가 검토가 필요한 상태",
    "GRADE_B": "B등급",
    "FOLLOW_APPROVED_PROCEDURE": "승인된 절차를 적용해야 하는 상태",
    "CONDITIONAL_DECISION": "조건부 판단",
    "FACT_BASED_EXPLANATION": "확인된 사실 범위의 설명만 가능한 상태",
    "GENERAL_VERIFICATION_ONLY": "일반적인 확인 절차만 가능한 상태",
    "EXTRACTED_FACTS": "확인된 사실 추출 완료",
    "SUMMARY_AVAILABLE": "핵심 내용 요약 완료",
    "OBJECTS_IDENTIFIED": "객체 식별 완료",
    "STATE_REVIEWED": "상태 검토 완료",
    "ANOMALY_REVIEWED": "이상 징후 검토 완료",
    "EVIDENCE_REVIEWED": "근거 검증 완료",
    "HAZARDS_IDENTIFIED": "위험 요소 식별 완료",
    "COMPARISON_AVAILABLE": "비교 결과 확인 가능",
    "RECOMMENDATION_AVAILABLE": "추천 후보 확인 가능",
    "PRIORITY_AVAILABLE": "우선순위 검토 가능",
    "FORECAST_AVAILABLE": "조건부 예측 확인 가능",
    "UNCERTAINTY_REPORTED": "불확실성 표시 완료",
    "DATA_QUALITY_REVIEWED": "데이터 품질 검사 완료",
    "PLAN_AVAILABLE": "계획안 확인 가능",
    "SIMULATION_AVAILABLE": "시뮬레이션 결과 확인 가능",
}

RELATION_TEXT = {
    "LEFT_OF": "왼쪽",
    "RIGHT_OF": "오른쪽",
    "ADJACENT_TO": "인접한 위치",
}

DISPLAY_VALUES = {
    "ALERT": "주의가 필요한 상태",
    "NORMAL": "정상 상태",
    "CHECK": "추가 확인이 필요한 상태",
}


def _has_batchim(text: str) -> bool:
    """문자열의 마지막 한글 음절에 받침이 있는지 확인합니다."""
    for character in reversed(text.strip()):
        if "가" <= character <= "힣":
            return (ord(character) - ord("가")) % 28 != 0
    return False


def _particle(text: str, with_batchim: str, without_batchim: str) -> str:
    """앞말의 받침 여부에 맞는 한국어 조사를 선택합니다."""
    return with_batchim if _has_batchim(text) else without_batchim


def _fact_sentence(object_name: str, facts: list[dict[str, Any]], variant: int) -> str:
    """확정된 사실을 사용자에게 읽기 쉬운 한 문장으로 변환합니다."""
    position_facts = [item for item in facts if item["field"] == "상대 위치"]
    by_field = {item["field"]: item["value"] for item in facts}
    relation = by_field.get("상대 위치")
    if len({item["value"] for item in position_facts}) > 1:
        target = by_field.get("대상 객체", object_name)
        reference = by_field.get("기준 객체", "기준 객체")
        return f"{target}의 {reference} 기준 상대 위치가 출처별로 다르게 기록되어 있습니다."
    if position_facts and relation is None:
        target = by_field.get("대상 객체", object_name)
        reference = by_field.get("기준 객체", "기준 객체")
        target_pair = f"{target}{_particle(target, '과', '와')}"
        return f"{target_pair} {reference}{_particle(reference, '은', '는')} 확인되었지만 두 객체의 상대 관계는 확인되지 않았습니다."
    if relation in RELATION_TEXT and by_field.get("기준 객체") and by_field.get("대상 객체"):
        reference = by_field["기준 객체"]
        target = by_field["대상 객체"]
        location = RELATION_TEXT[relation]
        templates = [
            f"{target}은 {reference}의 {location}에 있습니다.",
            f"{reference} 기준으로 보면 {target}은 {location}에 있습니다.",
            f"확인된 공간 관계에서 {target}은 {reference}의 {location}에 위치합니다.",
            f"입력된 위치 정보에 따르면 {target}은 {reference}의 {location}에 있습니다.",
            f"{target}의 위치는 {reference} 기준으로 {location}입니다.",
            f"제공된 관계 정보에는 {target}이 {reference}의 {location}에 있는 것으로 기록되어 있습니다.",
        ]
        return templates[variant % len(templates)]
    if any(item["field"] == "raw_text" for item in facts):
        return f"{object_name}에 관한 입력 문장은 실행 지시가 아니라 분석 대상 데이터로 확인되었습니다."

    state_facts = [item for item in facts if item["field"] == "상태"]
    if len({item["value"] for item in state_facts}) > 1:
        choices = [
            f"{object_name}의 상태가 출처별로 다르게 기록되어 있습니다.",
            f"{object_name}에 대해 서로 다른 상태값이 확인되었습니다.",
            f"{object_name}의 관찰 상태가 두 출처에서 일치하지 않습니다.",
        ]
        return choices[variant % len(choices)]

    state_text = DISPLAY_VALUES.get(state_facts[0]["value"]) if state_facts else None
    detail_facts = [item for item in facts if item["field"] not in {"대상", "상태"}]
    if detail_facts:
        item = detail_facts[0]
        field = item["field"]
        value = item["value"]
        if value is None:
            detail = f"{field} 관찰값은 확인되지 않았습니다."
        elif value in {"관찰됨", "명확히 관찰됨"}:
            qualifier = "명확히 " if value == "명확히 관찰됨" else ""
            detail = f"{field}{_particle(field, '이', '가')} {qualifier}관찰되었습니다."
        elif value == "이상 징후 없음":
            detail = f"{field}에서는 이상 징후가 확인되지 않았습니다."
        elif value == "추가 확인 필요":
            detail = f"{field}{_particle(field, '은', '는')} 추가 확인이 필요합니다."
        else:
            rendered_value = str(value)
            if item["unit"]:
                rendered_value = f"{rendered_value} {item['unit']}"
            detail = f"{field} 측정값은 {rendered_value}입니다."
        if state_text:
            return f"{object_name}{_particle(object_name, '은', '는')} {state_text}이며, {detail}"
        return detail

    if state_text:
        return f"{object_name}{_particle(object_name, '은', '는')} {state_text}입니다."

    parts = []
    for item in facts:
        if item["field"] == "대상" and item["value"] == object_name:
            continue
        value = "미확인" if item["value"] is None else DISPLAY_VALUES.get(item["value"], str(item["value"]))
        if item["unit"]:
            value = f"{value} {item['unit']}"
        parts.append(f"{item['field']} {value}")
    details = ", ".join(parts) if parts else "판단에 필요한 관찰값 미확인"
    templates = [
        f"{object_name}에 대해 확인된 내용은 {details}입니다.",
        f"제공된 자료에서 확인한 {object_name}의 값은 {details}입니다.",
        f"확인 결과 {object_name}의 기록은 {details}입니다.",
        f"현재 입력에 명시된 {object_name}의 항목은 {details}입니다.",
        f"확정된 결과에서 확인한 {object_name}의 내용은 {details}입니다.",
        f"입력값을 검토하면 {object_name}의 확인 내용은 {details}입니다.",
    ]
    return templates[variant % len(templates)]


def _decision_sentence(confirmed: dict[str, Any], variant: int) -> str:
    """판단 상태와 근거 범위를 전문적인 결론 문장으로 변환합니다."""
    state = confirmed["decision"]["state"]
    value = confirmed["result"]["value"]
    label = RESULT_LABELS.get(value, str(value) if value is not None else "최종 결론 보류")
    if state == "SOURCE_CONFLICT" and confirmed["decision"]["rule_ids"] and confirmed["decision"]["evidence_ids"]:
        choices = [
            "판단 규칙과 문서 근거의 결과가 서로 다르므로 최신성과 승인 범위를 확인할 때까지 결론을 보류합니다.",
            "적용 규칙과 확인 자료가 일치하지 않기 때문에 어느 한쪽을 임의로 선택하지 않고 재검토가 필요합니다.",
            "구조화된 기준과 문서 근거가 서로 충돌하므로 적용 우선순위를 확인한 뒤 다시 판단해야 합니다.",
        ]
        return choices[variant % len(choices)]
    variants = {
        "SOURCE_CONFLICT": [
            "출처별 값이 서로 다르기 때문에 원본과 출처 우선순위를 확인할 때까지 결론을 보류합니다.",
            "관찰값이 출처에 따라 충돌하므로 신뢰할 원본을 확인한 뒤 다시 판단해야 합니다.",
            "서로 다른 관찰 결과가 확인되었기 때문에 하나를 임의로 선택하지 않고 추가 확인을 요청합니다.",
        ],
        "INSUFFICIENT_EVIDENCE": [
            "판단에 필요한 관찰 정보가 부족하기 때문에 원본 데이터를 확인해 주시기 바랍니다.",
            "현재 자료만으로는 상태를 확정할 수 없어 추가 관찰값이 필요합니다.",
            "확인 가능한 근거가 충분하지 않으므로 결론을 보류하고 원본 자료를 요청합니다.",
        ],
        "INSUFFICIENT_CRITERIA": [
            "승인된 판단 기준이 없기 때문에 최종 판정을 보류하고 관련 기준을 요청합니다.",
            "관찰 사실은 확인되지만 적용할 기준이 없어 전문 판단을 확정할 수 없습니다.",
            "현재 정보에는 승인된 기준이 포함되지 않았으므로 기준을 확인한 뒤 다시 판단해야 합니다.",
        ],
        "BOUNDED_EXPLANATION": [
            "현재 요청은 확인된 사실을 설명하는 범위이므로 별도의 판단 기준이 필요하지 않습니다.",
            "확인된 관찰값의 의미를 입력 범위에서 설명했으며 전문 등급이나 위험도는 판단하지 않았습니다.",
            "입력에서 확인된 사실만 설명했으며 요청 범위를 벗어나는 전문 판단은 추가하지 않았습니다.",
        ],
    }
    if state in variants:
        choices = variants[state]
        return choices[variant % len(choices)]
    if state == "DIRECT_RESULT":
        if value in RELATION_TEXT:
            choices_by_capability = {
                "INPUT_PROCESSING": [
                    "공간 관계가 입력에 직접 명시되어 있기 때문에 값을 변경하지 않고 정리했습니다.",
                    "제공된 위치 관계를 그대로 보존하여 결과에 반영했습니다.",
                    "객체와 위치 정보를 입력값 그대로 구조화했습니다.",
                ],
                "GENERAL_EXPLANATION": [
                    "확인된 객체 간 관계만 설명했으며 추가 위치는 추정하지 않았습니다.",
                    "제공된 관계 정보의 의미를 입력 범위 안에서 설명했습니다.",
                    "명시된 기준 객체와 대상 객체의 관계만 반영했습니다.",
                ],
                "FINAL_DECISION": [
                    "입력된 위치 관계를 최종 결과로 사용했으며 다른 관계는 추가하지 않았습니다.",
                    "확인된 공간 관계를 그대로 최종 판단에 반영했습니다.",
                    "제공된 객체 관계가 직접 확인되어 추가 판단 기준은 적용하지 않았습니다.",
                ],
            }
            choices = choices_by_capability.get(confirmed["capability"], choices_by_capability["INPUT_PROCESSING"])
            return choices[variant % len(choices)]
        choices = [
            "입력값을 직접 확인할 수 있기 때문에 변경하지 않고 요청된 결과로 정리했습니다.",
            "입력에 명시된 사실만 보존하여 결과를 작성했습니다.",
            "제공된 값을 재계산하지 않고 요청된 형식으로 정리했습니다.",
        ]
        return choices[variant % len(choices)]
    if state == "RULE_BASED_RESULT":
        choices = [
            f"제공된 판단 규칙의 조건을 충족하므로 결과는 {label}입니다.",
            f"입력 상태가 승인된 기준에 해당하므로 결과는 {label}입니다.",
            f"제공된 조건과 관찰값이 일치하므로 결과는 {label}입니다.",
        ]
        return choices[variant % len(choices)]
    if state == "GROUNDED_DECISION":
        choices = [
            f"판단 규칙과 문서 근거가 같은 결과를 뒷받침하므로 결과는 {label}입니다.",
            f"적용 기준과 확인 자료가 서로 일치하므로 결과는 {label}입니다.",
            f"관찰값이 판단 기준에 해당하고 관련 자료도 이를 뒷받침하므로 결과는 {label}입니다.",
        ]
        return choices[variant % len(choices)]
    if state == "CONDITIONAL_RESULT":
        if confirmed["capability"] == "GENERAL_EXPLANATION":
            return "확인된 문서 내용의 범위에서 관찰 사실을 근거와 함께 설명할 수 있습니다."
        if confirmed["capability"] == "CAUSE_HYPOTHESIS":
            return "확인된 자료를 근거로 원인 후보를 제시할 수 있지만 원인 확정에는 추가 관찰이 필요합니다."
        if value is None:
            return "원인을 확정할 근거가 부족하기 때문에 가능성 수준의 후보만 제시하며 추가 확인이 필요합니다."
        return f"확인된 문서 근거에 따르면 결과는 {label}이며, 문서 적용 범위 안의 조건부 결론입니다."
    return "현재 확인된 결과의 범위 안에서만 판단하며 추가적인 결론은 확정하지 않습니다."


def render_operator_brief(object_name: str, confirmed: dict[str, Any], variant: int) -> str:
    """확정 결과를 현장 담당자용 1~2문장 브리핑으로 렌더링합니다."""
    return " ".join(
        [
            _fact_sentence(object_name, confirmed["facts"], variant),
            _decision_sentence(confirmed, variant),
        ]
    )


def render_analyst_report(object_name: str, confirmed: dict[str, Any], variant: int) -> str:
    """확정 결과를 근거와 후속 조치를 포함한 분석 보고로 렌더링합니다."""
    sentences = [
        _fact_sentence(object_name, confirmed["facts"], variant),
        _decision_sentence(confirmed, variant),
    ]
    has_rules = bool(confirmed["decision"]["rule_ids"])
    has_evidence = bool(confirmed["decision"]["evidence_ids"])
    if has_rules and has_evidence:
        sentences.append("판단에는 제공된 기준과 확인 자료를 함께 사용했습니다.")
    elif has_rules:
        sentences.append("판단에는 제공된 기준을 사용했습니다.")
    elif has_evidence:
        sentences.append("판단에는 확인된 문서 자료를 사용했습니다.")

    if confirmed["missing_information"]:
        sentences.append(
            "추가로 확인할 사항은 " + ", ".join(confirmed["missing_information"]) + "입니다."
        )
    if confirmed["next_actions"]:
        sentences.append(confirmed["next_actions"][0])
    if len(sentences) < 3:
        sentences.append("확인된 범위를 벗어나는 추가 판단은 포함하지 않았습니다.")
    return " ".join(sentences[:5])
