# LLM 학습 데이터 생성기 | 시나리오 설계와 분할 검증

**더픽트 기업부설연구소 · AI 개발 인턴 · 팀 프로젝트**<br>
Python · SFT · JSONL · RAG · SHA-256

같은 질문이라도 참조할 규칙과 문서가 있는지에 따라 답할 수 있는 범위가 달라집니다. **11개 업무 유형에 필요한 기능을 정의하고, 근거가 부족한 상황까지 학습용 대화로 구성하는 도구를 개발했습니다.**

점검 기록에 수치는 있지만 판정 기준이 없을 때, 모델이 근거 없는 결론까지 학습할 수 있습니다. 그래서 같은 업무도 참조할 규칙과 문서의 유무에 따라 나눴습니다. [시나리오](scenario.py)에는 관측 사실과 기대 행동을 따로 기록하고, 생성된 대화가 이 조건을 지키는지 확인합니다.

## 업무 조건을 학습 데이터로 바꾸는 과정

```mermaid
flowchart LR
    A["키워드 · 업무 유형"] --> B["기능과 지식 연결 조건"]
    B --> C["합성 관측과 시나리오"]
    C --> D["대화 형식 검증"]
    D --> E["도메인별 분할 저장"]
    E --> F["파일 해시와 입력 중복 검사"]
```

기존 인턴 프로젝트를 공개하면서 데이터 생성, 문장 표현, 검증과 저장을 모듈별로 나눴습니다. 같은 시드에서 리팩터링 전후 세 분할의 레코드 해시가 일치하는지 확인했습니다.

## 입력 한 건에서 학습 예시까지

예를 들어 `철도 · 교량 · 균열`과 `이상현상`을 입력하면 업무 유형에 맞는 기능을 찾습니다. 해당 도메인에 연결된 지식이 없으면 관측 가능한 내용만 다루고, 규칙과 문서가 모두 연결된 기능에는 두 근거를 대조하는 시나리오를 추가합니다.

| 제가 맡은 부분 | 코드 |
|---|---|
| 업무별 필수·선택 기능과 지식이 필요할 때만 추가할 기능을 구분 | [task_registry.py](task_registry.py) |
| 키워드와 연결된 규칙·검색 자료를 찾고, 후보가 동점이면 자동 연결 보류 | [knowledge_registry.py](knowledge_registry.py) |
| 합성 관측 생성과 출력 문장 구성 | [generation.py](generation.py) · [rendering.py](rendering.py) |
| 시나리오를 대화로 변환하고 입력·응답 형식 검증 | [scenario.py](scenario.py) |
| JSONL 저장 및 파일·분할 검증 | [dataset_io.py](dataset_io.py) |
| 중복 레코드를 제거하고 기능·상황·출력 형식별로 번갈아 배치 | [mixing.py](mixing.py) |

## 같은 예시와 비슷한 순서가 반복될 때

![기능별로 뭉친 9건에서 중복 1건을 제거한 후 A와 B가 교차하는 8건으로 재배치](docs/mixing.svg)

`_mix_records`는 예시 전체를 일정한 형식으로 직렬화해 SHA-256으로 중복을 찾습니다. 이후 기능·시나리오 유형·출력 형식으로 묶은 각 그룹에서 한 건씩 꺼냅니다. 아래 코드는 [중복 제거 테스트](test_build_4b_dataset.py#L219)의 입력을 단순화했습니다.

```python
from mixing import _mix_records

rows = [
    {"example": {"messages": [{"role": "user", "content": f"{kind}-{i}"}]},
     "spec": {"capability": kind, "scenario_family": "standard",
              "output_mode": "OPERATOR_BRIEF"}}
    for kind in ("A", "B") for i in range(4)
]
rows.append(rows[0])
mixed, duplicates = _mix_records(rows, seed=42)
print(len(rows), len(mixed), duplicates)
print(" ".join(row["spec"]["capability"] for row in mixed))
```

```text
9 8 1
B A B A B A B A
```

## 10,304건을 검증한 방법

| 학습 | 검증 | 테스트 | 분할 간 완전히 같은 사용자 입력 |
|---:|---:|---:|---:|
| 7,728건 | 1,288건 | 1,288건 | **0건** |

1. 서로 다른 도메인을 학습·검증·테스트에 배치했습니다.
2. [검증 함수](dataset_io.py#L216)에서 파일 해시, 레코드 수, 출력 형식과 전체 예시 중복을 확인합니다.
3. [사용자 입력 검사](dataset_io.py#L206)에서는 사용자 메시지의 순서와 내용을 대조합니다. 응답만 바꾼 동일 입력이 다른 분할에 들어가면 검증에 실패합니다.

### 요청 문구를 재사용해도 중복이 0건인 이유

**0건**은 분할을 넘나들며 사용자 메시지 전체가 같은 경우를 센 결과입니다. 시나리오에서 요청 문구만 꺼내면 세 분할에 공통으로 등장하는 문구는 **12개**입니다. 같은 요청이라도 대상과 관측값이 달라질 수 있어 두 지표를 나눴습니다.

[공통 문구 집계](dataset_io.py#L246) 결과는 생성한 `manifest.json`의 `shared_request_templates`에서 확인할 수 있습니다.

## 생성 및 재검증

공개용 지시문과 합성 입력으로 같은 규모의 JSONL을 생성합니다. 기본 시드는 42이며 생성한 파일은 Git 추적 대상에서 제외했습니다.

```sh
python build_4b_dataset.py --output-dir data/4b --seed 42
python build_4b_dataset.py --output-dir data/4b --validate-only
python -m unittest discover -v
```
