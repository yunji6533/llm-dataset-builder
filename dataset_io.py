"""JSONL 입출력과 파일 단위 무결성 검증."""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

from dataset_spec import (
    GENERATOR_SYSTEM_PROMPT, MODES, OUTPUT_MODES, PROMPT_VERSION,
    SCENARIO_SCHEMA_VERSION, SYSTEM_PROMPT, compact_json,
)
from generation import (
    build_dataset, build_keyword_dataset, keyword_generation_plan, normalize_task_type, strata,
)
from knowledge_registry import DEFAULT_REGISTRY_PATH
from scenario import (
    generated_scenario, generated_target, validate_example, validate_generator_training_example,
)
from task_registry import CAPABILITY_REGISTRY_VERSION, TASK_REGISTRY


def prompt_metadata(examples: list[dict[str, Any]]) -> dict[str, Any]:
    """데이터셋에 실제 포함된 동적 System Prompt의 개수와 해시를 반환합니다."""
    prompts = sorted({generated_target(example)["messages"][0]["content"] for example in examples})
    return {
        "count": len(prompts),
        "sha256": hashlib.sha256(compact_json(prompts).encode("utf-8")).hexdigest(),
    }


def sha256_file(path: Path) -> str:
    """파일 내용을 스트리밍하여 SHA-256 해시를 계산합니다."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def distribution(examples: list[dict[str, Any]]) -> dict[str, dict[str, int]]:
    """학습 예제의 타입·기능·지식·판단·출력 모드 분포를 집계합니다."""
    counters = {
        name: Counter()
        for name in ["task_types", "capabilities", "knowledge_modes", "decision_states", "output_modes"]
    }
    for example in examples:
        spec = generated_scenario(example)
        if spec is not None:
            counters["task_types"][spec["task_type"]] += 1
            counters["capabilities"][spec["capability"]] += 1
            counters["knowledge_modes"][spec["knowledge_mode"]] += 1
            counters["decision_states"][spec["expected_behavior"]["decision"]["state"]] += 1
            counters["output_modes"][spec["output_mode"]] += 1
            continue
        user = json.loads(example["messages"][1]["content"])
        confirmed = user["confirmed_result"]
        counters["task_types"][user["task"]["type"]] += 1
        counters["capabilities"][user["task"]["capability"]] += 1
        counters["knowledge_modes"][confirmed["knowledge_mode"]] += 1
        counters["decision_states"][confirmed["decision"]["state"]] += 1
        counters["output_modes"][user["output_mode"]] += 1
    return {name: dict(sorted(counter.items())) for name, counter in counters.items()}


def style_metrics(examples: list[dict[str, Any]]) -> dict[str, Any]:
    """System Prompt와 assistant 출력의 길이 및 반복 지표를 계산합니다."""
    targets = [generated_target(example) for example in examples]
    system_prompts = Counter(example["messages"][0]["content"] for example in targets)
    assistant_outputs = Counter(example["messages"][2]["content"] for example in targets)
    lengths: dict[str, list[int]] = {mode: [] for mode in OUTPUT_MODES}
    for example in targets:
        user = json.loads(example["messages"][1]["content"])
        lengths[user["output_mode"]].append(len(example["messages"][2]["content"]))
    return {
        "unique_system_prompts": len(system_prompts),
        "unique_assistant_outputs": len(assistant_outputs),
        "max_assistant_repeat_ratio": round(max(assistant_outputs.values()) / len(examples), 6),
        "average_assistant_chars_by_mode": {
            mode: round(sum(values) / len(values), 1) if values else 0 for mode, values in lengths.items()
        },
        "average_system_prompt_chars": round(
            sum(len(prompt) * count for prompt, count in system_prompts.items()) / len(examples), 1
        ),
    }


def write_dataset(output_dir: Path, seed: int = 42) -> dict[str, Any]:
    """기본 데이터 split과 재현 가능한 manifest를 디스크에 저장합니다."""
    output_dir.mkdir(parents=True, exist_ok=True)
    splits = build_dataset(seed)
    manifest: dict[str, Any] = {
        "dataset": "capability-contract-scenario-generator-4b",
        "version": "8.0.0",
        "purpose": "keyword-type-capability-contract-to-scenario-spec",
        "format": "messages-jsonl",
        "assistant_target": "scenario_spec_v1",
        "seed": seed,
        "prompt_version": PROMPT_VERSION,
        "scenario_schema_version": SCENARIO_SCHEMA_VERSION,
        "capability_registry_version": CAPABILITY_REGISTRY_VERSION,
        "task_types": TASK_REGISTRY,
        "knowledge_modes": MODES,
        "output_modes": OUTPUT_MODES,
        "valid_strata": len(strata()),
        "runtime_system_prompt_sha256": hashlib.sha256(SYSTEM_PROMPT.encode("utf-8")).hexdigest(),
        "generator_system_prompt_sha256": hashlib.sha256(
            GENERATOR_SYSTEM_PROMPT.encode("utf-8")
        ).hexdigest(),
        "training_prompts": prompt_metadata([row for rows in splits.values() for row in rows]),
        "shared_request_templates": shared_request_templates(splits),
        "splits": {},
        "limitations": [
            "입력 요청 하나당 Scenario Spec 하나를 생성하고 Python compiler가 최종 messages JSONL을 조립한다.",
            "도메인 전문 지식 원문을 학습하지 않고 지식 모드별 생성 행동만 학습한다.",
            "새 Capability는 실행 시 계약을 제공하여 확장하며 공통 Schema가 바뀔 때만 재학습한다.",
            "SPATIAL_ANALYSIS는 이미지가 아니라 이미 추출된 객체와 관계 입력을 처리한다.",
            "안전 또는 규제 환경에 배포하기 전에 사람 검수와 모델별 평가가 필요하다.",
            "선택한 4B 모델의 공식 chat template로 토큰화해야 한다.",
        ],
    }
    seen: set[str] = set()
    for split, examples in splits.items():
        path = output_dir / f"{split}.jsonl"
        with path.open("w", encoding="utf-8", newline="\n") as handle:
            for example in examples:
                fingerprint = hashlib.sha256(compact_json(example).encode("utf-8")).hexdigest()
                if fingerprint in seen:
                    raise ValueError("split 간 중복 예제가 발견되었습니다.")
                seen.add(fingerprint)
                handle.write(compact_json(example) + "\n")
        manifest["splits"][split] = {
            "file": path.name,
            "records": len(examples),
            "sha256": sha256_file(path),
            "distribution": distribution(examples),
            "style_metrics": style_metrics(examples),
        }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


def write_keyword_dataset(
    output_dir: Path,
    keywords: list[str],
    task_type: str,
    samples_per_stratum: int | None = None,
    context: str = "",
    seed: int = 42,
    knowledge_registry_path: Path = DEFAULT_REGISTRY_PATH,
    assumed_knowledge_mode: str | None = None,
) -> dict[str, Any]:
    """키워드 기반 학습 JSONL과 검증용 manifest를 저장합니다."""
    output_dir.mkdir(parents=True, exist_ok=True)
    generation = keyword_generation_plan(
        keywords, task_type, samples_per_stratum, knowledge_registry_path, assumed_knowledge_mode
    )
    examples = build_keyword_dataset(
        keywords,
        task_type,
        samples_per_stratum,
        context,
        seed,
        knowledge_registry_path,
        assumed_knowledge_mode,
    )
    path = output_dir / "train.jsonl"
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for example in examples:
            handle.write(compact_json(example) + "\n")
    normalized_type = normalize_task_type(task_type)
    manifest = {
        "dataset": "generic-agent-core-4b-keyword",
        "version": "5.0.0",
        "format": "messages-jsonl",
        "seed": seed,
        "input": {"keywords": list(dict.fromkeys(item.strip() for item in keywords if item.strip())), "type": normalized_type, "context": context.strip() or None},
        "task_types": {normalized_type: TASK_REGISTRY[normalized_type]},
        "capability_plan": generation["capabilities"],
        "knowledge_resolution": generation["knowledge"],
        "knowledge_modes": sorted({item["knowledge_mode"] for item in generation["capabilities"]}),
        "output_modes": OUTPUT_MODES,
        "runtime_system_prompt_sha256": hashlib.sha256(SYSTEM_PROMPT.encode("utf-8")).hexdigest(),
        "training_prompts": prompt_metadata(examples),
        "splits": {
            "train": {
                "file": path.name,
                "records": len(examples),
                "sha256": sha256_file(path),
                "distribution": distribution(examples),
                "style_metrics": style_metrics(examples),
            }
        },
        "limitations": [
            "키워드는 맥락화에만 사용하며 도메인 전문 기준과 단위를 임의로 생성하지 않는다.",
            "실제 배포 전 사람 검수와 모델별 평가가 필요하다.",
        ],
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest


def _check_user_input(example: dict[str, Any], split: str, owners: dict[bytes, str]) -> None:
    messages = [m["content"] for m in example["messages"] if m["role"] == "user"]
    if not messages:
        raise ValueError("사용자 메시지가 없습니다.")
    digest = hashlib.sha256(compact_json(messages).encode("utf-8")).digest()
    previous = owners.setdefault(digest, split)
    if previous != split:
        raise ValueError(f"사용자 입력이 {previous} 및 {split}에 중복됩니다.")


def validate_dataset(output_dir: Path) -> int:
    """manifest 해시와 모든 JSONL 레코드를 검증하고 총 건수를 반환합니다."""
    manifest = json.loads((output_dir / "manifest.json").read_text(encoding="utf-8"))
    seen: set[str] = set()
    input_owners: dict[bytes, str] = {}
    total = 0
    for split, details in manifest["splits"].items():
        path = output_dir / details["file"]
        if sha256_file(path) != details["sha256"]:
            raise ValueError(f"{split} 파일 해시가 manifest와 다릅니다.")
        count = 0
        with path.open(encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, 1):
                example = json.loads(line)
                if example.get("messages", [{}])[0].get("content") == GENERATOR_SYSTEM_PROMPT:
                    validate_generator_training_example(example)
                else:
                    validate_example(example)
                fingerprint = hashlib.sha256(compact_json(example).encode("utf-8")).hexdigest()
                if fingerprint in seen:
                    raise ValueError(f"{path}:{line_number}: split 간 중복 예제")
                seen.add(fingerprint)
                _check_user_input(example, split, input_owners)
                count += 1
        if count != details["records"]:
            raise ValueError(f"{split} 레코드 수가 manifest와 다릅니다.")
        total += count
    return total


def shared_request_templates(splits: dict[str, list[dict[str, Any]]]) -> int:
    """모든 분할에 공통으로 쓰인 요청 문구만 센다. 전체 입력 중복과 별도 지표다."""
    if len(splits) < 2:
        return 0
    phrases = [
        {json.loads(generated_target(row)["messages"][1]["content"])["request"] for row in rows}
        for rows in splits.values()
    ]
    return len(set.intersection(*phrases))
