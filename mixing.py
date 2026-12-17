"""시나리오별로 전체 레코드의 중복을 제거하고 순서를 섞는다."""
import hashlib
import random
from collections import defaultdict
from typing import Any

from build_4b_dataset import compact_json


def _mix_records(
    records: list[dict[str, Any]],
    seed: int = 42,
) -> tuple[list[dict[str, Any]], int]:
    """중복을 제거하고 Capability·상황·출력 형식 버킷을 라운드로빈으로 섞습니다."""

    buckets: dict[
        tuple[str, str, str],
        list[dict[str, Any]],
    ] = defaultdict(list)

    seen: set[str] = set()
    duplicates = 0

    for record in records:
        fingerprint = hashlib.sha256(
            compact_json(record["example"]).encode("utf-8")
        ).hexdigest()

        if fingerprint in seen:
            duplicates += 1
            continue

        seen.add(fingerprint)

        spec = record["spec"]

        buckets[
            (
                spec["capability"],
                spec["scenario_family"],
                spec["output_mode"],
            )
        ].append(record)

    rng = random.Random(seed)

    for bucket in buckets.values():
        rng.shuffle(bucket)

    keys = list(buckets)
    rng.shuffle(keys)

    mixed: list[dict[str, Any]] = []

    while keys:
        next_keys = []

        for key in keys:
            mixed.append(
                buckets[key].pop()
            )

            if buckets[key]:
                next_keys.append(key)

        keys = next_keys

    return mixed, duplicates
