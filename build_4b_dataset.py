"""데이터셋 생성 명령과 기존 Python 호출 경로."""
import argparse
from pathlib import Path

from knowledge_registry import DEFAULT_REGISTRY_PATH
from dataset_spec import (
    SYSTEM_PROMPT, GENERATOR_SYSTEM_PROMPT, SCENARIO_SCHEMA_VERSION, PROMPT_VERSION,
    OUTPUT_MODES, OUTPUT_MODE_SCHEDULE, SUMMARY_OPENERS, ACTION_OPENERS, CAPABILITY_MAP, MODES,
    OUTPUT_FIELDS, DECISION_STATES, CASE_SCHEDULE, REQUESTS, STATES, DOMAINS, compact_json,
)
from rendering import (
    RESULT_LABELS, RELATION_TEXT, DISPLAY_VALUES, render_operator_brief, render_analyst_report,
)
from scenario import (
    generation_request_for_example, scenario_spec_for_example, compile_scenario_spec,
    validate_scenario_spec, make_generator_training_example, generated_scenario,
    generated_target, validate_generator_training_example, validate_example,
)
from generation import (
    normalize_task_type, fact, result_payload, output, result_value, knowledge_bundle,
    standard_observations, direct_capability, missing_requirement, standard_output,
    failure_output, make_example, strata, build_dataset, keyword_generation_plan,
    build_keyword_dataset, build_keyword_generation_jobs,
)
from dataset_io import (
    prompt_metadata, sha256_file, distribution, style_metrics, write_dataset,
    write_keyword_dataset, validate_dataset,
)

__all__ = [
    "SYSTEM_PROMPT", "GENERATOR_SYSTEM_PROMPT", "SCENARIO_SCHEMA_VERSION", "PROMPT_VERSION",
    "OUTPUT_MODES", "OUTPUT_MODE_SCHEDULE", "SUMMARY_OPENERS", "ACTION_OPENERS",
    "CAPABILITY_MAP", "MODES", "OUTPUT_FIELDS", "DECISION_STATES", "CASE_SCHEDULE", "REQUESTS",
    "STATES", "DOMAINS", "compact_json", "RESULT_LABELS", "RELATION_TEXT", "DISPLAY_VALUES",
    "render_operator_brief", "render_analyst_report", "generation_request_for_example",
    "scenario_spec_for_example", "compile_scenario_spec", "validate_scenario_spec",
    "make_generator_training_example", "generated_scenario", "generated_target",
    "validate_generator_training_example", "validate_example", "normalize_task_type", "fact",
    "result_payload", "output", "result_value", "knowledge_bundle", "standard_observations",
    "direct_capability", "missing_requirement", "standard_output", "failure_output",
    "make_example", "strata", "build_dataset", "keyword_generation_plan",
    "build_keyword_dataset", "build_keyword_generation_jobs", "prompt_metadata", "sha256_file",
    "distribution", "style_metrics", "write_dataset", "write_keyword_dataset",
    "validate_dataset",
]


def main() -> int:
    """명령행 인자를 해석하여 데이터 생성 또는 검증 작업을 실행합니다."""
    parser = argparse.ArgumentParser(description="4B Generic Agent Core 멀티태스크 SFT JSONL을 생성합니다.")
    parser.add_argument("--output-dir", type=Path, default=Path("data/4b"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--keywords", nargs="+")
    parser.add_argument("--type")
    parser.add_argument("--context", default="")
    parser.add_argument("--knowledge-registry", type=Path, default=DEFAULT_REGISTRY_PATH)
    args = parser.parse_args()
    if args.validate_only:
        print(f"검증 완료: {validate_dataset(args.output_dir)}개 레코드")
    elif args.keywords or args.type:
        if not args.keywords or not args.type:
            parser.error("키워드 기반 생성에는 --keywords와 --type이 모두 필요합니다.")
        manifest = write_keyword_dataset(
            args.output_dir,
            args.keywords,
            args.type,
            None,
            args.context,
            args.seed,
            args.knowledge_registry,
        )
        print(f"생성 완료: {manifest['splits']['train']['records']}개 레코드 -> {args.output_dir}")
    else:
        manifest = write_dataset(args.output_dir, args.seed)
        total = sum(item["records"] for item in manifest["splits"].values())
        print(f"생성 완료: {total}개 레코드 -> {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
