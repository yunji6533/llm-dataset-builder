# LLM 학습 데이터 생성기

**더픽트 기업부설연구소 · AI 개발 인턴 · 팀 프로젝트**
Python · JSONL · SFT · RAG

키워드와 업무 유형을 입력하면 학습 시나리오를 구성하고, 모델 학습용 대화를 JSONL로 생성하는 도구를 개발했습니다. **11개 업무 유형의 기능 정의, 지식 연결 조건, 데이터 생성과 검증**을 담당했습니다.

## 생성 과정

| 제가 맡은 부분 | 코드 |
|---|---|
| 업무별 필수·선택 기능과 지식이 필요할 때만 추가할 기능을 구분 | [task_registry.py](task_registry.py) |
| 키워드와 연결된 규칙·검색 자료를 찾고, 후보가 동점이면 자동 연결 보류 | [knowledge_registry.py](knowledge_registry.py) |
| 시나리오를 대화로 변환하고 입력·응답 형식, 파일 해시 검증 | [build_4b_dataset.py](build_4b_dataset.py) |
| 중복 레코드를 제거하고 기능·상황·출력 형식별로 번갈아 배치 | [mixing.py](mixing.py) |

## 데이터 검증

학습과 평가에 서로 다른 도메인을 배치했습니다. 세 분할의 사용자 메시지를 서로 대조해 완전히 동일한 입력이 재사용되는지 확인했습니다.

| 학습 | 검증 | 테스트 | 분할 간 동일 입력 |
|---:|---:|---:|---:|
| 7,728건 | 1,288건 | 1,288건 | **0건** |

공개판은 별도 지시문과 합성 데이터로 같은 규모의 **10,304건**을 생성합니다. 원본 학습 파일은 포함하지 않습니다.

## 실행

```sh
python build_4b_dataset.py --output-dir data/4b --seed 42
python build_4b_dataset.py --output-dir data/4b --validate-only
python -m unittest discover -v
```

[테스트](test_build_4b_dataset.py)에서 지식 연결이 없는 경우와 규칙·문서가 모두 연결된 경우를 비교할 수 있습니다.
