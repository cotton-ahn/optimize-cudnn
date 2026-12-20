# 여러 버전의 추천과 다른 모델의 실측 결과를 함께 활용하기

[RTX 2080 Ti에서 46개 버전, 10개 입력 조건으로 진행한 실험과 DB](benchmarks/scale/README.md)

새 모델에서 엔진을 고를 때 두 가지 질문을 따로 다룹니다.

1. **어떤 대체 엔진을 쓸 수 있는가?** 과거 cuDNN 버전의 추천을 모으고 현재 GPU와 cuDNN에서
   실행 가능한지, 수치가 맞는지, 한 연산의 GPU 시간이 짧아지는지를 측정합니다.
2. **그중 어느 연산을 바꾸면 전체 학습이 빨라지는가?** 다른 모델에서 한 곳씩 바꿔 본
   학습 스텝 시간으로 후보를 정렬합니다. 새 모델에서 예측 조합과 대조 조합을 다시 비교하고
   별도의 3에폭 전체 학습에서 시간과 정확도를 확인합니다.

## 1. 원래 계획한 버전과 연산 조건이 모두 있는지 확인

[버전별 수집 방법](survey.md)으로 만든 런타임 목록, `engine-capture` 결과와 수집 폴더를 사용합니다.
아래 명령은 저장소 루트에서 실행합니다. 경로는 예시입니다. `runtimes.json`은 조사를 시작할 때 정한
전체 버전 목록입니다. 실행 파일을 잃어버렸다면 [준비 스크립트](../examples/prepare_history.py)로 복구한 뒤
동일한 입력 목록으로 `survey_matrix.py --resume`을 실행합니다.

```bash
r=runs/my-survey
python -m optimize_cudnn survey-index --database "$r/survey.sqlite3" --inputs "$r"/captures/*.json
python -m examples.check_survey_coverage --runtimes "$r/runtimes.json" \
  --inputs "$r"/baselines/*.json --captures "$r/captures" \
  --database "$r/survey.sqlite3" --output "$r/coverage.json"
```

검사기는 입력 전체에서 고유 연산 조건을 모읍니다. 각 버전에서 실제 로드된 라이브러리와
그래프 식별자, 모드별 추천, 엔진 설정 범위, DB에 들어간 내용을 대조합니다.
보고서의 `verified_cells`는 검증한 버전과 연산 조건의 조합 수입니다. `complete`가 거짓이면
종료 코드가 0이 아니므로 누락된 빌드나 조건을 확인하세요.

## 2. 현재 환경에서 전부 시도했는지 확인

다음은 한 입력에 대한 예시입니다. `--require-runtimes`를 지정하면 각 그래프에 대한 모든 필수 버전의
정상 수집 기록이 있어야 합니다. GPU에서 실행할 때는 현재 환경의 라이브러리만 사용합니다.

```bash
base="$r/baselines/resnet18-64.json"
python -m optimize_cudnn survey-tune --baseline "$base" --database "$r/survey.sqlite3" \
  --require-runtimes "$r/runtimes.json" --state "$r/res64.sqlite3" \
  --output "$r/res64.json" --repeats 24 --workspace-mib 1024 --probe-engines
python -m examples.check_timing_coverage --baseline "$base" --database "$r/survey.sqlite3" \
  --state "$r/res64.sqlite3" --winners "$r/res64.json" \
  --runtimes "$r/runtimes.json" --output "$r/res64-coverage.json"
```

`distinct_proposals`는 같은 연산에서 추천 엔진과 세부 설정이 같은 경우를 한 번만 셉니다.
`attempted`는 실행 불가나 수치 검증 실패까지 포함합니다. `statuses.ok`는 정상 측정 수입니다.
검증한 선택의 출처는 `winners`에서 확인합니다. `reference_pair`는 9.10.2.21 또는 9.29.0.40에서
추천된 설정이고 `beyond_pair`는 두 버전 밖에서만 추천된 설정입니다. `no_heuristic`은 추가로
탐색한 설정 중 수집한 추천에 없는 경우입니다. 모든 추천을 시도해도 엔진의 가능한 세부 설정 조합은 더 많습니다.

## 3. 전체 모델의 단일 교체 기록 쌓기

```bash
python -m optimize_cudnn engine-validate --model resnet18 --shape 64x64 --batch-size 64 \
  --precision fp16 --candidates "$r/res64.json" --output-dir "$r/res64-single" \
  --strategy sparse --max-swaps 1 --sparse-group 4 --search-only --workspace-mib 1024 \
  --step-warmup 2 --step-count 4 --step-pairs 2
python -m examples.measurement_database --database "$r/steps.sqlite3" "$r/res64-single"
```

같은 DB에 새 실행 폴더를 계속 추가할 수 있습니다. 같은 결과를 다시 넣어도 중복 집계하지 않습니다.
기록은 모델, 입력과 배치, 시드, 연산 조건과 활성화한 조합, 측정 순서와 시간, 학습 지표로 연결됩니다.
학습에 쓸 때는 정확한 런타임과 정밀도가 일치하고 기본 설정에서 한 곳만 바꿔 본 측정만 고릅니다.
따라서 DB에 있는 전체 비교 수와 회귀에 사용하는 행 수가 다릅니다.

## 4. 새 모델에 대한 추천과 대조 실험

```bash
python -m optimize_cudnn engine-capture --model resnet34 --plugin examples.custom_model:build \
  --shape 64x64 --batch-size 64 --precision fp16 --output "$r/baselines/resnet34-64.json"
python -m examples.compare_recommendations --baseline "$r/baselines/resnet34-64.json" \
  --candidates "$r/res64.json" --database "$r/steps.sqlite3" --output-dir "$r/res34-race" \
  --warmup 2 --steps 8 --pairs 5
python -m examples.tree_report "$r/res34-race" --finalists --output "$r/res34-combinations.csv"
```

ResNet-34의 실제 그래프와 기본 엔진이 일치하는 ResNet-18 후보만 사용합니다.
같은 연산이 반복되면 새 모델에서 관측한 호출 횟수를 사용합니다. 일치하는 후보가 없는 다른 계열이라면
새 모델의 그래프로 1~2단계를 먼저 수행해 새 후보 파일을 만드세요. 이 경우 새 모델의 연산별 GPU 시간 측정이 필요합니다.

기본적으로 대상과 같은 이름의 모델은 학습 데이터에서 빠집니다. 같은 계열의 다른 이름도 제외하려면
`--exclude-model`을 반복 지정합니다. 실험을 시작하기 전의 후보, 예측 순위, 훈련에 사용한 실행별 건수,
조합 목록을 `operations.json`에 저장합니다. `--database`를 생략하면 대조 조합만 잽니다.

| 조합 | 선택 방법 |
|---|---|
| `default`, `all` | 기본 설정, 실행 가능한 후보 전체 |
| `CONV_FORWARD`, `CONV_BWD_DATA`, `CONV_BWD_FILTER` | 순전파, 입력 기울기, 필터 기울기만 변경 |
| `operator/25pct` | 개별 연산 절감 시간과 호출 횟수의 곱이 큰 상위 25% |
| `predicted/25pct` | 회귀로 예측한 전체 스텝 시간 개선 폭 상위 25% |
| `predicted/positive` | 개선 폭 예측값이 양수인 모든 교체 |

각 순위 방식에서 1개, 2개, 상위 50%도 함께 비교합니다. 릿지 회귀는 연산별 시간, 방향과 호출 수,
텐서 크기와 배치 방식, 엔진과 세부 설정, 작업 공간을 사용합니다. 실행마다 같은 총 가중치를 부여합니다.
같은 연산과 완전히 같은 엔진 설정이 과거에 있었다면 해당 실측 개선 폭의 중앙값과 회귀 예측을 섞습니다.
일치하는 기록이 한 건이면 둘을 반씩 반영하고, 기록이 많을수록 실측에 더 큰 비중을 둡니다.
새 모델에서 측정한 스텝 시간은 순위를 예측한 뒤에만 사용합니다.

## 5. 여러 GPU에서 전체 학습 검증

아래 예시에서는 회귀 추천과 연산별 절감량 순위에서 같은 수의 연산을 고르고, 전체 교체도 검증합니다.
두 조합의 실제 연산 번호가 같다면 한 번만 검증하세요. `name` 대신 `"rank": 1`을 쓰면 스텝 측정 결과로
가장 빠른 교체 조합을 고릅니다. 이 경우 예측 모델 자체의 성능과 구분해야 합니다.

```json
[
  {"source":"runs/my-survey/res34-race","output":"runs/my-survey/predicted","name":"predicted/25pct"},
  {"source":"runs/my-survey/res34-race","output":"runs/my-survey/operator","name":"operator/25pct"},
  {"source":"runs/my-survey/res34-race","output":"runs/my-survey/all","name":"all"}
]
```

```bash
python -m examples.parallel_validation --jobs jobs.json --devices 0 1 --seed 1755
```

같은 시드에서 기본과 교체를 같은 GPU의 별도 프로세스에서 비교합니다. 네 시드의 선실행 순서는
기본·교체·교체·기본입니다. 일부 작업만 완료됐다면 원래 명령에 `--resume`을 붙입니다.
각 조합은 모든 시드에서 속도와 품질, 엔진 실행 확인을 통과해야 `validated.json`에 교체 규칙이 남습니다.
선택이 끝나도 설치된 파이썬 환경은 그대로 유지됩니다.
