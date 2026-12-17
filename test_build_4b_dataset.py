"""v8 Capability 계약 기반 Scenario Generator 데이터 생성 계약을 테스트합니다."""

import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from build_4b_dataset import (
    CAPABILITY_MAP,
    GENERATOR_SYSTEM_PROMPT,
    OUTPUT_MODES,
    build_dataset,
    build_keyword_generation_jobs,
    build_keyword_dataset,
    generated_target,
    keyword_generation_plan,
    strata,
    validate_dataset,
    validate_example,
    validate_generator_training_example,
    write_keyword_dataset,
)
from knowledge_registry import match_domain
from task_registry import (
    TASK_REGISTRY,
    capability_contract,
    capability_tier,
    compose_training_prompt,
    conditional_capabilities,
    normalize_task_type,
)
from mixing import _mix_records
from dataset_io import _check_user_input, shared_request_templates


class SplitIntegrityTest(unittest.TestCase):
    def test_same_input_cannot_cross_splits_even_when_answer_changes(self):
        owners = {}
        example = {"messages": [{"role": "user", "content": "같은 질문"},
                                {"role": "assistant", "content": "첫 답변"}]}
        _check_user_input(example, "train", owners)
        example["messages"][1]["content"] = "다른 답변"
        _check_user_input(example, "train", owners)
        with self.assertRaisesRegex(ValueError, "train 및 test"):
            _check_user_input(example, "test", owners)


class Build4BDatasetTest(unittest.TestCase):
    """v8 생성기의 핵심 데이터 품질과 지식 연결 동작을 확인합니다."""

    def test_registry_has_eleven_public_types(self) -> None:
        """사용자가 선택할 Type이 중복을 통합한 11개 범주인지 확인합니다."""
        self.assertEqual(len(TASK_REGISTRY), 11)
        self.assertEqual(normalize_task_type("공간"), "SPATIAL_ANALYSIS")
        self.assertEqual(normalize_task_type("추천"), "DECISION_SUPPORT")
        self.assertEqual(normalize_task_type("이상현상"), "STATE_ANOMALY_ANALYSIS")

    def test_capabilities_have_one_inclusion_tier(self) -> None:
        """각 Type의 Capability가 필수·선택·조건부 중 한 계층에만 속하는지 확인합니다."""
        for task_type, spec in TASK_REGISTRY.items():
            combined = spec["required"] + spec["optional"] + conditional_capabilities(task_type)
            self.assertEqual(len(combined), len(set(combined)))
            self.assertTrue(spec["required"])

    def test_dynamic_prompts_change_with_contract(self) -> None:
        """학습 Prompt가 Capability와 지식 및 출력 모드에 따라 구체적으로 달라지는지 확인합니다."""
        first = compose_training_prompt("SPATIAL_ANALYSIS", "SPATIAL_RELATION", "NONE", "OPERATOR_BRIEF")
        second = compose_training_prompt("SPATIAL_ANALYSIS", "SAFETY_ASSESSMENT", "ONTOLOGY", "ANALYST_REPORT")
        self.assertNotEqual(first, second)
        self.assertIn("공간 관계", first)
        self.assertIn("Ontology", second)
        self.assertIn("존댓말", first)

    def test_default_registry_generates_base_capabilities_only(self) -> None:
        """등록 지식이 없으면 조건부 기능을 빼고 NONE 모드의 기본 기능만 생성하는지 확인합니다."""
        plan = keyword_generation_plan(["철도", "교량", "균열"], "이상현상", 10)
        capabilities = {item["capability"] for item in plan["capabilities"]}
        self.assertFalse(plan["knowledge"]["matched"])
        self.assertTrue(all(item["knowledge_mode"] == "NONE" for item in plan["capabilities"]))
        self.assertTrue(set(TASK_REGISTRY["STATE_ANOMALY_ANALYSIS"]["required"]).issubset(capabilities))
        self.assertTrue(set(TASK_REGISTRY["STATE_ANOMALY_ANALYSIS"]["optional"]).issubset(capabilities))
        self.assertFalse(set(conditional_capabilities("STATE_ANOMALY_ANALYSIS")) & capabilities)

    def test_connected_knowledge_activates_only_supported_conditionals(self) -> None:
        """활성 지식이 명시적으로 지원하는 조건부 Capability만 올바른 모드로 추가하는지 확인합니다."""
        registry = {
            "version": "test",
            "domains": [{
                "id": "rail-safety",
                "keywords": ["철도", "교량"],
                "types": ["STATE_ANOMALY_ANALYSIS"],
                "ontology": {"enabled": True, "status": "active", "id": "ont-1", "version": "1", "capabilities": ["RISK_ASSESSMENT", "GRADE_CLASSIFICATION"]},
                "rag": {"enabled": True, "status": "active", "id": "rag-1", "version": "2", "capabilities": ["RISK_ASSESSMENT", "ANOMALY_CASE_GROUNDING"]},
            }],
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "registry.json"
            path.write_text(json.dumps(registry, ensure_ascii=False), encoding="utf-8")
            plan = keyword_generation_plan(["철도", "교량", "균열"], "이상현상", 10, path)
        by_capability = {item["capability"]: item for item in plan["capabilities"]}
        self.assertEqual(by_capability["RISK_ASSESSMENT"]["knowledge_mode"], "HYBRID")
        self.assertEqual(by_capability["GRADE_CLASSIFICATION"]["knowledge_mode"], "ONTOLOGY")
        self.assertEqual(by_capability["ANOMALY_CASE_GROUNDING"]["knowledge_mode"], "RAG")

    def test_each_type_has_distinct_ontology_and_rag_expansion(self) -> None:
        """모든 Type이 목적에 맞는 서로 다른 Ontology와 RAG 조건부 기능을 가집니다."""
        ontology_groups = []
        rag_groups = []
        for spec in TASK_REGISTRY.values():
            self.assertTrue(spec["conditional"]["ONTOLOGY"])
            self.assertTrue(spec["conditional"]["RAG"])
            ontology_groups.append(tuple(spec["conditional"]["ONTOLOGY"]))
            rag_groups.append(tuple(spec["conditional"]["RAG"]))
        self.assertEqual(len(ontology_groups), len(set(ontology_groups)))
        self.assertEqual(len(rag_groups), len(set(rag_groups)))

    def test_assumed_hybrid_mode_activates_all_type_capabilities(self) -> None:
        """웹에서 두 지식을 있다고 가정하면 조건부 기능까지 HYBRID 사례로 생성하는지 확인합니다."""
        plan = keyword_generation_plan(
            ["철도", "교량", "균열"],
            "이상현상",
            4,
            assumed_knowledge_mode="HYBRID",
        )
        self.assertTrue(plan["knowledge"]["assumed"])
        self.assertTrue(plan["knowledge"]["ontology"]["available"])
        self.assertTrue(plan["knowledge"]["rag"]["available"])
        self.assertEqual(
            {item["capability"] for item in plan["capabilities"]},
            set(CAPABILITY_MAP["STATE_ANOMALY_ANALYSIS"]),
        )
        self.assertTrue(all(item["knowledge_mode"] == "HYBRID" for item in plan["capabilities"]))

    def test_information_processing_splits_ontology_rag_and_hybrid_capabilities(self) -> None:
        """정보 처리 조건부 기능을 Ontology·RAG·Hybrid 목적에 맞게 각각 추가합니다."""
        base = keyword_generation_plan(["문서", "항목"], "정보처리", 4, assumed_knowledge_mode="NONE")
        ontology = keyword_generation_plan(["문서", "항목"], "정보처리", 4, assumed_knowledge_mode="ONTOLOGY")
        rag = keyword_generation_plan(["문서", "항목"], "정보처리", 4, assumed_knowledge_mode="RAG")
        hybrid = keyword_generation_plan(["문서", "항목"], "정보처리", 4, assumed_knowledge_mode="HYBRID")
        base_caps = {item["capability"] for item in base["capabilities"]}
        ontology_caps = {item["capability"] for item in ontology["capabilities"]}
        rag_caps = {item["capability"] for item in rag["capabilities"]}
        hybrid_caps = {item["capability"] for item in hybrid["capabilities"]}
        self.assertFalse({"THRESHOLD_EVALUATION", "EVIDENCE_GROUNDING", "RULE_EVIDENCE_CROSSCHECK"} & base_caps)
        self.assertIn("THRESHOLD_EVALUATION", ontology_caps)
        self.assertNotIn("EVIDENCE_GROUNDING", ontology_caps)
        self.assertIn("EVIDENCE_GROUNDING", rag_caps)
        self.assertNotIn("THRESHOLD_EVALUATION", rag_caps)
        self.assertTrue({"THRESHOLD_EVALUATION", "EVIDENCE_GROUNDING", "RULE_EVIDENCE_CROSSCHECK"}.issubset(hybrid_caps))

    def test_ambiguous_domain_match_is_not_auto_connected(self) -> None:
        """동일 점수의 도메인이 둘이면 잘못 연결하지 않고 기본 모드로 남기는지 확인합니다."""
        registry = {"domains": [
            {"id": "a", "keywords": ["교량"], "types": ["SPATIAL_ANALYSIS"]},
            {"id": "b", "keywords": ["교량"], "types": ["SPATIAL_ANALYSIS"]},
        ]}
        self.assertIsNone(match_domain(["교량"], "SPATIAL_ANALYSIS", registry))

    def test_keyword_examples_are_valid_and_mixed(self) -> None:
        """기본 생성량에서 세 출력 모드와 동적 Prompt를 포함한 유효한 학습 예제가 생성되는지 확인합니다."""
        examples = build_keyword_dataset(["물류", "팔레트", "지게차"], "공간", 40)
        output_modes = Counter()
        prompts = set()
        for example in examples:
            validate_example(example)
            user = json.loads(example["messages"][1]["content"])
            output_modes[user["output_mode"]] += 1
            prompts.add(example["messages"][0]["content"])
            self.assertEqual(user["task"]["type"], "SPATIAL_ANALYSIS")
        self.assertEqual(set(output_modes), set(OUTPUT_MODES))
        self.assertGreater(len(prompts), 3)

    def test_keyword_manifest_records_plan_and_validates(self) -> None:
        """저장된 JSONL과 manifest가 생성 계획 및 해시 검증을 통과하는지 확인합니다."""
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            manifest = write_keyword_dataset(output, ["제조", "모터", "진동"], "추천", 8)
            self.assertEqual(manifest["version"], "5.0.0")
            self.assertEqual(manifest["input"]["type"], "DECISION_SUPPORT")
            self.assertEqual(validate_dataset(output), manifest["splits"]["train"]["records"])
            self.assertTrue(manifest["capability_plan"])

    def test_base_dataset_keeps_every_declared_combination(self) -> None:
        """회귀용 베이스가 출처별로 허용된 Type·Capability·Knowledge 조합만 포함하는지 확인합니다."""
        splits = build_dataset()
        for task_type, capability, mode in strata():
            if capability_tier(task_type, capability) == "conditional":
                self.assertIn(capability, conditional_capabilities(task_type, mode))
        self.assertEqual({name: len(rows) for name, rows in splits.items()}, {"train": 7728, "validation": 1288, "test": 1288})
        self.assertEqual(shared_request_templates(splits), 12)
        sample = splits["train"][0]
        self.assertEqual(sample["messages"][0]["content"], GENERATOR_SYSTEM_PROMPT)
        validate_generator_training_example(sample)
        generated = json.loads(sample["messages"][2]["content"])
        self.assertEqual(generated["schema_version"], "1.0.0")
        compiled = generated_target(sample)
        self.assertEqual([item["role"] for item in compiled["messages"]], ["system", "user", "assistant"])
        self.assertNotIn("confirmed_result", json.loads(compiled["messages"][1]["content"]))

    def test_generator_request_contains_runtime_capability_contract(self) -> None:
        """Generator 요청이 태그 이름만이 아니라 실행 가능한 Capability 계약 전체를 제공하는지 확인합니다."""
        _, jobs = build_keyword_generation_jobs(["물류", "팔레트"], "공간", assumed_knowledge_mode="NONE")
        request = jobs[0]["request"]["generation_request"]
        self.assertEqual(
            request["capability_contract"],
            capability_contract(request["task_type"], request["capability"]),
        )
        self.assertTrue(request["capability_contract"]["required_inputs"])
        self.assertTrue(request["capability_contract"]["scenario_families"])

    def test_generation_quota_is_fixed_by_capability_contract(self) -> None:
        """웹 입력값이 아니라 Capability 중요도와 계층에 따라 생성량이 고정되는지 확인합니다."""
        first = keyword_generation_plan(["설비", "센서"], "정보처리", 4)
        second = keyword_generation_plan(["설비", "센서"], "정보처리", 80)
        self.assertEqual(first["capabilities"], second["capabilities"])
        self.assertTrue(all(item["samples"] >= 20 for item in first["capabilities"]))

    def test_final_records_are_deduplicated_and_balanced(self) -> None:
        """최종 학습 행이 중복 제거 후 Capability 버킷 사이에 섞이는지 확인합니다."""
        records = []
        for capability in ("A", "B"):
            for index in range(4):
                records.append({
                    "example": {"messages": [{"role": "assistant", "content": f"{capability}-{index}"}]},
                    "spec": {"capability": capability, "scenario_family": "standard", "output_mode": "OPERATOR_BRIEF"},
                })
        records.append(records[0])
        mixed, duplicates = _mix_records(records)
        self.assertEqual(duplicates, 1)
        self.assertEqual(len(mixed), 8)
        self.assertTrue(all(
            mixed[index]["spec"]["capability"] != mixed[index + 1]["spec"]["capability"]
            for index in range(len(mixed) - 1)
        ))

    def test_generation_jobs_include_the_public_contract(self) -> None:
        generation, jobs = build_keyword_generation_jobs(
            ["철도", "교량", "균열"],
            "STATE_ANOMALY_ANALYSIS",
            4,
            assumed_knowledge_mode="HYBRID",
        )
        self.assertEqual(len(jobs), sum(item["samples"] for item in generation["capabilities"]))
        self.assertTrue(all(job["messages"][0]["content"] == GENERATOR_SYSTEM_PROMPT for job in jobs))
        self.assertTrue(all(len(job["messages"]) == 2 for job in jobs))


if __name__ == "__main__":
    unittest.main()
