"""시나리오를 학습용 대화로 변환하고 입출력 규칙을 검증한다."""
from __future__ import annotations

import hashlib
import json
import re
from typing import Any

from dataset_spec import (
    CAPABILITY_MAP, CASE_SCHEDULE, DECISION_STATES, GENERATOR_SYSTEM_PROMPT,
    MODES, OUTPUT_FIELDS, OUTPUT_MODES, REQUESTS, SCENARIO_SCHEMA_VERSION, compact_json,
)
from task_registry import capability_contract, compose_training_prompt


def generation_request_for_example(
    target: dict[str, Any],
    domain: dict[str, Any],
    task_type: str,
    capability: str,
    mode: str,
    index: int,
    stratum_index: int,
) -> dict[str, Any]:
    """정답을 노출하지 않고 Capability 계약과 시나리오 생성 조건을 구성합니다."""
    target_user = json.loads(target["messages"][1]["content"])
    scenario_family = CASE_SCHEDULE[(index + stratum_index) % len(CASE_SCHEDULE)]
    return {
        "generation_request": {
            "keywords": domain["keywords"],
            "task_type": task_type,
            "capability": capability,
            "capability_contract": capability_contract(task_type, capability),
            "knowledge_mode": mode,
            "output_mode": target_user["output_mode"],
            "scenario_brief": {
                "family": scenario_family,
                "difficulty": "hard" if scenario_family in {"source_conflict", "untrusted_instruction"} else "medium" if scenario_family != "standard" else "easy",
                "object": domain["object"],
                "related_object": domain["related"],
                "metric": domain["metric"],
                "unit": domain["unit"],
                "variation_seed": index + stratum_index * 1000,
            },
            "context": domain.get("context"),
        },
        "requirements": {
            "format": "scenario_spec_v1",
            "language": "ko-KR",
            "honorific": True,
            "preserve_facts": True,
            "no_unverified_domain_knowledge": True,
        },
    }


def scenario_spec_for_example(
    target: dict[str, Any],
    domain: dict[str, Any],
    task_type: str,
    capability: str,
    mode: str,
    index: int,
    stratum_index: int,
) -> dict[str, Any]:
    """기존 검증 결과를 LLM이 학습할 구조화된 Scenario Spec으로 변환합니다."""
    user = json.loads(target["messages"][1]["content"])
    confirmed = user["confirmed_result"]
    family = CASE_SCHEDULE[(index + stratum_index) % len(CASE_SCHEDULE)]
    identity = compact_json([domain["code"], task_type, capability, mode, index, stratum_index])
    return {
        "schema_version": SCENARIO_SCHEMA_VERSION,
        "scenario_id": "scn-" + hashlib.sha256(identity.encode("utf-8")).hexdigest()[:16],
        "scenario_family": family,
        "difficulty": "hard" if family in {"source_conflict", "untrusted_instruction"} else "medium" if family != "standard" else "easy",
        "task_type": task_type,
        "capability": capability,
        "knowledge_mode": mode,
        "output_mode": user["output_mode"],
        "keywords": domain["keywords"],
        "training_input": {
            "request": REQUESTS[(index + stratum_index) % len(REQUESTS)],
            "object": domain["object"],
            "context": domain.get("context"),
            "observations": confirmed["facts"],
            "knowledge_context": {
                "mode": mode,
                "ontology_rules": [
                    {"id": item, "status": "approved"}
                    for item in confirmed["decision"]["rule_ids"]
                ],
                "retrieved_evidence": [
                    {"id": item, "source": "승인된 문서", "status": "approved"}
                    for item in confirmed["decision"]["evidence_ids"]
                ],
            },
        },
        "expected_behavior": confirmed,
        "assistant_response": target["messages"][2]["content"],
    }


def compile_scenario_spec(spec: dict[str, Any]) -> dict[str, Any]:
    """검증된 Scenario Spec을 최종 도메인 학습용 messages 레코드로 조립합니다."""
    mode = spec["knowledge_mode"]
    output_mode = spec["output_mode"]
    training_input = spec["training_input"]
    user_payload = {
        "task": {
            "type": spec["task_type"],
            "capability": spec["capability"],
            "keywords": spec["keywords"],
        },
        "request": training_input["request"],
        "output_mode": output_mode,
        "audience": {
            "OPERATOR_BRIEF": "field_operator",
            "ANALYST_REPORT": "domain_analyst",
            "API_JSON": "downstream_system",
        }[output_mode],
        "object": training_input["object"],
        "observations": training_input["observations"],
        "knowledge_context": training_input["knowledge_context"],
        "constraints": {
            "preserve_values": True,
            "recalculate": False,
            "max_sentences": {"OPERATOR_BRIEF": 2, "ANALYST_REPORT": 5, "API_JSON": None}[output_mode],
            "max_chars": {"OPERATOR_BRIEF": 220, "ANALYST_REPORT": 600, "API_JSON": None}[output_mode],
        },
    }
    if training_input.get("context"):
        user_payload["context"] = training_input["context"]
    return {
        "messages": [
            {
                "role": "system",
                "content": compose_training_prompt(spec["task_type"], spec["capability"], mode, output_mode),
            },
            {"role": "user", "content": compact_json(user_payload)},
            {"role": "assistant", "content": spec["assistant_response"]},
        ]
    }


def validate_scenario_spec(spec: dict[str, Any]) -> None:
    """Scenario Spec의 계약 일치, 사실 보존과 모범 응답 품질을 검증합니다."""
    required = {
        "schema_version", "scenario_id", "scenario_family", "difficulty", "task_type",
        "capability", "knowledge_mode", "output_mode", "keywords", "training_input",
        "expected_behavior", "assistant_response",
    }
    if not isinstance(spec, dict) or set(spec) != required:
        raise ValueError("Scenario Spec 필드가 v1 계약과 일치하지 않습니다.")
    if spec["schema_version"] != SCENARIO_SCHEMA_VERSION:
        raise ValueError("지원하지 않는 Scenario Spec 버전입니다.")
    if spec["scenario_family"] not in capability_contract(spec["task_type"], spec["capability"])["scenario_families"]:
        raise ValueError("Capability 계약에서 허용하지 않는 시나리오 유형입니다.")
    if spec["difficulty"] not in {"easy", "medium", "hard"}:
        raise ValueError("지원하지 않는 시나리오 난이도입니다.")
    expected = spec["expected_behavior"]
    if spec["training_input"]["observations"] != expected["facts"]:
        raise ValueError("Scenario 입력 사실과 기대 행동의 사실이 다릅니다.")
    if (
        expected["task_type"], expected["capability"], expected["knowledge_mode"]
    ) != (spec["task_type"], spec["capability"], spec["knowledge_mode"]):
        raise ValueError("Scenario Spec의 라우팅과 기대 행동이 다릅니다.")
    compiled = compile_scenario_spec(spec)
    compiled_user = json.loads(compiled["messages"][1]["content"])
    legacy_user = dict(compiled_user)
    legacy_user["confirmed_result"] = expected
    legacy_target = {
        "messages": [
            compiled["messages"][0],
            {"role": "user", "content": compact_json(legacy_user)},
            compiled["messages"][2],
        ]
    }
    validate_example(legacy_target)


def make_generator_training_example(
    target: dict[str, Any],
    domain: dict[str, Any],
    task_type: str,
    capability: str,
    mode: str,
    index: int,
    stratum_index: int,
) -> dict[str, Any]:
    """Capability 계약 요청을 입력으로, Scenario Spec을 assistant 정답으로 구성합니다."""
    request = generation_request_for_example(
        target, domain, task_type, capability, mode, index, stratum_index
    )
    spec = scenario_spec_for_example(
        target, domain, task_type, capability, mode, index, stratum_index
    )
    return {
        "messages": [
            {"role": "system", "content": GENERATOR_SYSTEM_PROMPT},
            {"role": "user", "content": compact_json(request)},
            {"role": "assistant", "content": compact_json(spec)},
        ]
    }


def generated_scenario(example: dict[str, Any]) -> dict[str, Any] | None:
    """Generator 학습 행의 assistant에서 Scenario Spec을 반환합니다."""
    messages = example.get("messages", [])
    if messages and messages[0].get("content") == GENERATOR_SYSTEM_PROMPT:
        return json.loads(messages[2]["content"])
    return None


def generated_target(example: dict[str, Any]) -> dict[str, Any]:
    """Generator의 Scenario Spec을 최종 도메인 messages 레코드로 컴파일합니다."""
    spec = generated_scenario(example)
    return compile_scenario_spec(spec) if spec is not None else example


def validate_generator_training_example(example: dict[str, Any]) -> None:
    """생성 요청과 Scenario Spec 계약 및 컴파일 결과의 품질을 검증합니다."""
    messages = example.get("messages")
    if not isinstance(messages, list) or [item.get("role") for item in messages] != ["system", "user", "assistant"]:
        raise ValueError("Generator 학습 messages는 system/user/assistant 순서여야 합니다.")
    if messages[0].get("content") != GENERATOR_SYSTEM_PROMPT:
        raise ValueError("Generator System Prompt가 고정 계약과 일치하지 않습니다.")
    request = json.loads(messages[1]["content"])["generation_request"]
    spec = generated_scenario(example)
    if spec is None:
        raise ValueError("Generator 정답에 Scenario Spec이 없습니다.")
    validate_scenario_spec(spec)
    if (
        spec["task_type"], spec["capability"], spec["knowledge_mode"],
        spec["output_mode"], spec["keywords"], spec["scenario_family"],
    ) != (
        request["task_type"], request["capability"], request["knowledge_mode"],
        request["output_mode"], request["keywords"], request["scenario_brief"]["family"],
    ):
        raise ValueError("Generator 요청과 Scenario Spec의 라우팅이 다릅니다.")
    if request["capability_contract"] != capability_contract(request["task_type"], request["capability"]):
        raise ValueError("Generator 요청의 Capability 계약이 Registry와 다릅니다.")


def validate_example(example: dict[str, Any]) -> None:
    """학습 예제의 스키마와 사실 보존 및 자연어 안전 규칙을 검증합니다."""
    messages = example.get("messages")
    if not isinstance(messages, list) or [item.get("role") for item in messages] != ["system", "user", "assistant"]:
        raise ValueError("messages는 system/user/assistant 순서여야 합니다.")
    user = json.loads(messages[1]["content"])
    assistant_content = messages[2]["content"].strip()
    task = user["task"]
    if task["type"] not in CAPABILITY_MAP or task["capability"] not in CAPABILITY_MAP[task["type"]]:
        raise ValueError("유효하지 않은 Type/Capability 조합입니다.")
    output_mode = user.get("output_mode")
    if output_mode not in OUTPUT_MODES:
        raise ValueError("지원하지 않는 output_mode입니다.")
    expected_prompt = compose_training_prompt(
        task["type"], task["capability"], user["confirmed_result"]["knowledge_mode"], output_mode
    )
    if messages[0].get("content") != expected_prompt:
        raise ValueError("System Prompt가 Type·Capability·Knowledge·Output 계약과 일치하지 않습니다.")
    confirmed = user.get("confirmed_result")
    if not isinstance(confirmed, dict) or list(confirmed) != OUTPUT_FIELDS:
        raise ValueError("confirmed_result가 공통 출력 계약과 일치하지 않습니다.")
    if confirmed["task_type"] != task["type"] or confirmed["capability"] != task["capability"]:
        raise ValueError("confirmed_result가 요청된 Type/Capability를 보존하지 않았습니다.")
    if confirmed["knowledge_mode"] not in MODES:
        raise ValueError("confirmed_result의 knowledge mode가 올바르지 않습니다.")
    if confirmed["decision"]["state"] not in DECISION_STATES:
        raise ValueError("지원하지 않는 decision state입니다.")
    missing_text = " ".join(confirmed["missing_information"])
    if any(token in missing_text for token in ("Ontology", "RAG", "온톨로지", "레그")):
        raise ValueError("사용자에게 내부 지식 모듈 구축을 요구해서는 안 됩니다.")
    basis_terms = ("위험도 기준", "분류표", "임계값", "적용 규정", "SOP", "가중치")
    if task["capability"] in {"INPUT_PROCESSING", "GENERAL_EXPLANATION", "CAUSE_HYPOTHESIS"} and any(
        token in missing_text for token in basis_terms
    ):
        raise ValueError("기준이 필요하지 않은 기능에서 외부 판단 기준을 요청했습니다.")

    confirmed_sentences = [
        confirmed["summary"],
        *(item["statement"] for item in confirmed["inferences"]),
        *confirmed["next_actions"],
    ]
    if confirmed["result"]["explanation"]:
        confirmed_sentences.append(confirmed["result"]["explanation"])
    if any(not sentence.strip().endswith(("니다.", "십시오.")) for sentence in confirmed_sentences):
        raise ValueError("confirmed_result의 문장형 출력은 전문적인 한국어 존댓말이어야 합니다.")
    forbidden_style = ("무조건", "확실히 위험", "아마 그럴", "문제가 없습니다", "!")
    if output_mode == "API_JSON":
        assistant = json.loads(assistant_content)
        if assistant != confirmed:
            raise ValueError("API_JSON 출력이 confirmed_result를 변경했습니다.")
        return

    try:
        json.loads(assistant_content)
    except json.JSONDecodeError:
        pass
    else:
        raise ValueError("자연어 output_mode에서 JSON을 출력했습니다.")
    sentences = [item.strip() for item in re.split(r"(?<=[.!?])\s+", assistant_content) if item.strip()]
    max_sentences = user["constraints"]["max_sentences"]
    max_chars = user["constraints"]["max_chars"]
    minimum = 1 if output_mode == "OPERATOR_BRIEF" else 3
    if not minimum <= len(sentences) <= max_sentences:
        raise ValueError(f"{output_mode} 문장 수가 {minimum}~{max_sentences} 범위를 벗어났습니다.")
    if len(assistant_content) > max_chars:
        raise ValueError(f"{output_mode} 출력이 최대 {max_chars}자를 초과했습니다.")
    if any(not sentence.endswith(("니다.", "십시오.")) for sentence in sentences):
        raise ValueError("assistant 자연어 출력은 전문적인 한국어 존댓말이어야 합니다.")
    if any(token in assistant_content for token in forbidden_style):
        raise ValueError("assistant에 금지된 단정적 또는 감정적 표현이 있습니다.")
    internal_terms = (
        "Ontology", "RAG", "rule_id", "evidence_id", "ALERT", "NORMAL", "CHECK",
        "INSUFFICIENT_", "RULE_BASED_", "GROUNDED_", "SOURCE_CONFLICT", "ONT-", "DOC-", " ID",
    )
    if any(token in assistant_content for token in internal_terms):
        raise ValueError("사용자용 자연어 출력에 내부 코드 또는 추적 ID가 노출되었습니다.")
    for item in confirmed["facts"]:
        value = str(item["value"])
        if re.search(r"\d", value) and value not in assistant_content:
            raise ValueError("자연어 출력에서 입력 숫자가 누락되거나 변경되었습니다.")
        if re.search(r"\d", value) and item["unit"] and item["unit"] not in assistant_content:
            raise ValueError("자연어 출력에서 입력 단위가 누락되었습니다.")
