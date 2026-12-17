"""키워드와 Type에 맞는 등록 Ontology와 RAG 연결을 Capability별로 판별합니다."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


DEFAULT_REGISTRY_PATH = Path(__file__).with_name("knowledge_registry.json")


def load_registry(path: Path = DEFAULT_REGISTRY_PATH) -> dict[str, Any]:
    """Knowledge Registry JSON을 읽고 최소 스키마를 검증합니다."""
    if not path.exists():
        return {"version": "1.0", "domains": []}
    registry = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(registry, dict) or not isinstance(registry.get("domains"), list):
        raise ValueError("knowledge registry는 domains 배열을 포함한 JSON 객체여야 합니다.")
    return registry


def _active(source: Any) -> bool:
    """지식 연결 설정이 활성화되고 승인된 상태인지 확인합니다."""
    return isinstance(source, dict) and source.get("enabled") is True and source.get("status") == "active"


def _supports(source: dict[str, Any], capability: str) -> bool:
    """연결된 지식 소스가 지정 Capability를 명시적으로 지원하는지 확인합니다."""
    capabilities = source.get("capabilities", [])
    return capability in capabilities or "*" in capabilities


def match_domain(keywords: list[str], task_type: str, registry: dict[str, Any]) -> dict[str, Any] | None:
    """키워드와 Type이 가장 많이 일치하는 단일 도메인 등록 항목을 찾습니다."""
    normalized = {item.strip().casefold() for item in keywords if item.strip()}
    matches: list[tuple[int, dict[str, Any]]] = []
    for domain in registry.get("domains", []):
        allowed_types = domain.get("types", ["*"])
        if task_type not in allowed_types and "*" not in allowed_types:
            continue
        tags = {str(item).strip().casefold() for item in domain.get("keywords", [])}
        score = len(normalized & tags)
        if score:
            matches.append((score, domain))
    if not matches:
        return None
    matches.sort(key=lambda item: item[0], reverse=True)
    if len(matches) > 1 and matches[0][0] == matches[1][0]:
        return None
    return matches[0][1]


def resolve_knowledge(
    keywords: list[str], task_type: str, capabilities: list[str], path: Path = DEFAULT_REGISTRY_PATH
) -> dict[str, Any]:
    """일치 도메인의 연결 상태로 각 Capability의 Knowledge Mode를 자동 결정합니다."""
    registry = load_registry(path)
    domain = match_domain(keywords, task_type, registry)
    modes: dict[str, str] = {}
    ontology = domain.get("ontology", {}) if domain else {}
    rag = domain.get("rag", {}) if domain else {}
    for capability in capabilities:
        has_ontology = _active(ontology) and _supports(ontology, capability)
        has_rag = _active(rag) and _supports(rag, capability)
        modes[capability] = "HYBRID" if has_ontology and has_rag else "ONTOLOGY" if has_ontology else "RAG" if has_rag else "NONE"
    return {
        "registry_version": registry.get("version"),
        "domain_id": domain.get("id") if domain else None,
        "matched": domain is not None,
        "ontology": {
            "available": _active(ontology),
            "id": ontology.get("id"),
            "version": ontology.get("version"),
        },
        "rag": {
            "available": _active(rag),
            "id": rag.get("id"),
            "version": rag.get("version"),
        },
        "capability_modes": modes,
    }
