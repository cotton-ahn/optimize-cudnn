# 모델 전체 학습 시간으로 엔진 조합 탐색하기

특정 입력에서 합성곱의 엔진을 바꾸면 전체 모델의 학습 스텝이 빨라지는지 확인합니다.
한 스텝에는 순전파, 손실 계산, 역전파와 AdamW 업데이트가 들어갑니다.
학습된 분류 트리 없이, 선택을 하나씩 바꾸고 몇 개의 경로를 남기는 **빔 탐색**을 사용합니다.

[RTX 2080 Ti에서 실행한 결과와 분기별 보고서](benchmarks/tree/README.md)

## 실행

현재 환경의 같은 모델, 크기, 배치, 정밀도로 [후보 파일](survey.md)을 먼저 만듭니다.
다음 예시는 Linux에서 cuDNN 9 엔진 교체 기능과 CUDA GPU 한 장을 사용합니다.
원래 후보 파일과 데이터 경로를 유지하고 같은 작업 디렉터리에서 명령을 실행하세요.

```bash
optimize-cudnn engine-validate --strategy tree \
  --model unet --shape 96x96 --batch-size 32 --precision fp16 \
  --candidates runs/unet-graph.json --output-dir runs/unet-tree \
  --beam-width 3 --passes 2 --step-warmup 3 --step-count 12 \
  --step-pairs 2 --recheck-pairs 2 --epochs 3 --trials 4 \
  --workspace-mib 1024 --workers 2 --download

optimize-cudnn engine-ablate --validation-dir runs/unet-tree \
  --output runs/unet-tree/ablation.json --step-pairs 5

python examples/tree_report.py runs/unet-tree --output runs/unet-switches.csv
```

마지막 두 명령은 선택 사항입니다. `--search-only`를 첫 명령에 붙이면 탐색만 실행합니다.
각 실행은 빈 출력 디렉터리를 사용합니다. 기존 후보나 설치된 설정은 변경되지 않습니다.

분기 탐색이 중단된 경우 원래 명령에 `--resume-tree`를 붙여 같은 출력 디렉터리에서 재개할 수 있습니다.
기존 프로세스가 종료됐는지 먼저 확인하세요. 요청 설정, 후보 목록, 온전하게 기록된 분기별 측정 순서와 선택을 대조합니다.
마지막 조합 비교까지 기록된 경우에는 이 옵션을 사용할 수 없습니다. 데이터셋과 모델 코드는 변경하지 말아야 합니다.

## 여러 출발점에서 탐색하고 소수 교체 조합을 전수조사하기

[U-Net과 MobileNet의 측정 결과, 출발점별 최종 순위와 학습 검증 기록](benchmarks/forest/README.md)

| `--strategy` | 탐색 방식 | 기본값 |
|---|---|---|
| `tree` | 기본과 전체 교체를 한 그룹에서 비교하며 경로 선택 | 전체에서 매번 3개 유지 |
| `forest` | 출발점마다 별도의 빔 탐색을 끝까지 진행하고, 아래의 소수 교체 전수조사도 실행 | 출발점별 3개 유지, 한 곳과 두 곳 교체 전수조사 |
| `sparse` | 지정한 수 이하의 교체 조합만 전수조사 | 한 곳과 두 곳 교체 전수조사 |

세 방법 모두 실제 학습 스텝 시간을 기준으로 합니다. 탐색만 마치고 결과를 확인하려면 다음과 같이 실행합니다.

```bash
optimize-cudnn engine-validate --strategy forest --max-swaps 2 \
  --model unet --shape 96x96 --batch-size 32 --precision fp16 \
  --candidates runs/unet-graph.json --output-dir runs/unet-forest \
  --beam-width 3 --passes 2 --search-seed 101 \
  --workspace-mib 1024 --workers 2 --search-only

python examples/search_status.py runs/unet-forest

optimize-cudnn engine-rerank --validation-dir runs/unet-forest \
  --seed 1747 --step-warmup 3 --step-count 12 --step-pairs 5 \
  --output runs/unet-rerank.json

optimize-cudnn engine-finalist --validation-dir runs/unet-forest \
  --rank 1 --seed 1748 --output-dir runs/unet-first
```

마지막 명령의 순위는 최초 탐색에서 **기본 설정을 제외한** 순위입니다. `engine-rerank`는 다른 배치에서
기본 설정과 결승에 오른 모든 조합을 새로 재고 원래 순위와 새 순위를 별도 파일에 기록합니다.
`ranked`의 빈 목록은 기본 설정입니다. 재측정 결과로 특정 조합을 학습하려면 `--rank 1` 대신
같은 실행의 연산 번호들을 `--operations`에 지정하세요. `--search-only`를 빼면 최초 탐색 직후 1위를 자동으로 학습 검증합니다.
진행률은 디스크에 기록된 완료 건수와 마지막 저장 시각을 보여줍니다. 프로세스 생존 여부는 별도로 확인하세요.

### 탐색이 얼마나 넓어지는가

* 후보가 35개라면 한 곳 교체 35개와 두 곳 교체 595개를 전부 잽니다. 79개라면 79개와 3,081개입니다.
  `--max-swaps 3`은 여기에 세 곳 교체를 추가합니다. `forest --max-swaps 0`은 빔 탐색만 합니다.
  전수조사 단위는 이 모델에서 실제 교체 가능한 연산 조건별로 고른 대체 엔진 한 개입니다.
* `--sparse-group`개씩 묶어 같은 그룹에서 기본 설정을 다시 잽니다. 기본값은 8개입니다.
  각 교체 수에서 기본 대비 시간 비율이 낮은 순서로 `--beam-width`개를 결승에 보냅니다.
  이 폭은 전수조사 측정 수에 영향을 주지 않습니다. 묶음마다 기준 시간이 다르므로 결승에서 다시 비교합니다.
* 다중 출발점 빔 탐색은 `default`, `all`, `forward`, `dgrad`, `wgrad`, `top10`, `random20`, `random50`, `random80`에서 출발합니다.
  순서대로 기본, 전체 교체, 순전파, 입력 기울기, 필터 기울기, 개별 연산 시간 단축률 상위 10%, 무작위 20%·50%·80%입니다.
  `--roots default all random50`처럼 직접 고를 수 있습니다. 활성 조합과 방문 순서가 모두 같으면 한 번만 탐색합니다.
  `--search-seed`는 모델 초기화와 데이터 시드를 고정한 채 탐색의 난수만 바꿉니다.
* 이전에 전체 학습을 통과한 파일을 `--prior runs/old/validated.json`으로 주면 `prior` 출발점이 추가됩니다.
  `--roots`도 지정한다면 목록에 `prior`를 넣으세요. 런타임이 같을 때 연산 식별자와 기존 엔진,
  교체 엔진, 세부 설정, 작업 메모리가 일치하는 항목만 사용합니다. 하나도 없으면 중단합니다.
* 출발점마다 마지막까지 독립적으로 경로를 남깁니다. 전체 분기 수는 출발점 수 × 조건 수 × 회차 수입니다.
  결승에서는 기본 설정, 전체 교체, 출발 조합, 각 경로의 생존 조합과 소수 교체 상위 조합을 모아 중복을 제거합니다.
  `sparse`에서는 기본과 소수 교체 상위 조합만 비교합니다. 전체 조합 공간의 최적점을 보장하지 않습니다.

## 분기에서 하는 일

1. 현재 GPU와 라이브러리, 작업 메모리 한도에 맞는 후보를 불러옵니다.
   실제 배치로 모델을 실행해 준비된 후보만 탐색합니다.
   탐색 단위는 입력 텐서의 크기와 배치, 자료형, 메모리 배치, 합성곱 속성, 연산 방향 등을 포함하는 cuDNN 연산 조건입니다.
   조건을 공유하는 여러 모듈은 한 번에 함께 바뀝니다.
2. `tree`에서는 CUDA Graph에서 측정한 절감 시간 순으로 조건을 방문합니다. 첫 경로는 기본 설정, 두 번째는 전부 교체한 설정입니다.
   이 방식에서 `--beam-width 1`은 기본 설정에서만 출발합니다. `forest`에서는 출발점별로 방문 순서가 다릅니다.
   각 경로에서 현재 조건을 유지한 경우와 전환한 경우를 모두 측정합니다. 이미 켜진 교체를 다시 끌 수도 있습니다.
   같은 분기의 중복 조합은 한 번만 평가합니다.
3. 조합마다 실제 학습 데이터의 동일한 한 배치를 GPU에서 재사용합니다. 블록마다 모델과 버퍼, 난수, 옵티마이저를 초기화합니다.
   FP16 탐색은 초기 손실 배율 128을 쓰며, 업데이트 생략, 유한하지 않은 손실, 교체 누락이 있으면 중단합니다.
   준비 스텝을 마치고 GPU를 동기화한 뒤 지정한 수의 스텝을 실행합니다. 마지막 동기화까지 걸린 시간을 스텝 수로 나눕니다.
   데이터 로딩, 전송, 초기 엔진 준비 시간은 이 값에서 빠집니다.
4. 조합 순서를 무작위로 정하고, 이어서 역순으로 한 번 더 측정합니다. 이 두 블록이 한 쌍입니다.
   두 방향에서 남길 조합이 다르면 `--recheck-pairs`만큼 전체 분기를 추가 측정합니다. 0이면 재측정을 생략합니다.
   각 조합의 쌍별 평균 시간 중 중앙값이 짧은 순서로 `--beam-width`개를 유지합니다. 동률이면 교체 수가 적은 쪽을 우선합니다.
5. 다음 회차에는 반대 방향으로 조건을 방문합니다. 마지막 생존 조합과 기본, 전부 교체한 조합을 최소 네 쌍씩 새로 측정합니다.
   기본 설정이 가장 빨라도 학습 비교용으로 교체가 있는 조합 중 가장 빠른 하나를 남깁니다.
   이 경우 `screened.json`의 `summary.default_won`이 참입니다.
6. 기본 설정과 교체 조합을 각각 새 프로세스에서 전체 데이터로 학습합니다.
   기본값은 3에폭, 시드 네 개이며 먼저 실행할 설정은 기본, 교체, 교체, 기본 순서입니다.
   탐색에 쓴 시드는 첫 번째 학습 시드와 같습니다. 탐색 중에는 꺼진 교체의 작업 공간도 예약되지만,
   독립 학습의 기본 설정에는 엔진 교체 기능을 로드하지 않습니다.
   데이터 로딩과 전송, 첫 에폭의 실행 계획 준비 시간이 학습 시간에 포함됩니다.

## 기록 해석

| 파일 | 내용 |
|---|---|
| `request.json` | 입력, 배치, 시드, 탐색 및 검증 설정 |
| `operations.json` | 0부터 시작하는 연산 번호에 해당하는 엔진, 세부 설정, 조건 식별자 |
| `tree.jsonl` | 분기별 부모, 조합, 측정 순서와 시간, 생존 경로, 마지막 재비교 |
| `decisions.json` | 같은 분기에서 다른 선택을 고정했을 때의 연산별 시간 변화 |
| `screened.json` | 실제 학습으로 확인할 임시 조합 |
| `pairs.json` | 시드별 기본 및 교체 학습의 에폭 시간, 테스트 지표, 판정 근거 |
| `validated.json` | 모든 학습 검증을 통과한 경우에만 교체 설정이 들어가는 파일 |
| `ablation.json` | 별도 명령에서 최종 후보 주변을 한 조건씩 바꿔 본 기록 |

여러 출발점에서 결승에 오른 조합의 순위와 출처를 CSV로 뽑을 수 있습니다.
`training_rank`는 기본 설정을 제외한 원래 순위이고 `recheck_rank`는 기본 설정을 포함한 재측정 순위입니다.
재측정 파일이 없으면 `--rerank`를 생략하세요.

```bash
python examples/tree_report.py runs/unet-forest --finalists \
  --rerank runs/unet-rerank.json --output runs/unet-finalists.csv
```

검증은 시드마다 전체 학습 시간 단축과 정확도 또는 평균 IoU 하락 1%p 이내를 요구합니다.
실제 실행된 엔진과 세부 설정도 프로파일로 확인합니다. `keep_default`일 때는 기본 설정으로 학습하세요.
첫 에폭 이후의 시간 합계는 참고용입니다. 첫 에폭에는 정상적인 학습도 포함됩니다.

### 다른 최종 후보도 3에폭 학습으로 확인하기

스텝 시간이 비슷해도 교체 수와 초기 준비 비용이 달라 전체 학습 결과가 바뀔 수 있습니다.
다음 명령은 마지막 비교에 올라온 **교체 조합 중 2위**를 새 프로세스에서 학습합니다.
기본 설정은 순위에서 빼고 별도로 다시 측정합니다. 원래와 같은 시드와 판정 기준을 사용합니다.

```bash
optimize-cudnn engine-finalist --validation-dir runs/unet-tree \
  --rank 2 --output-dir runs/unet-second
```

여기서 순위는 모델 전체의 조합 순위입니다. `survey-tune --rank`는 연산 하나의 대체 엔진 순위를 뜻합니다.
탐색에 사용했던 원본 후보 파일이 필요합니다. 원래 디렉터리의 학습 기록은 유지됩니다.

원하는 교체만 남기려면 `--rank` 대신 해당 탐색의 `operations.json`이나 CSV에 있는 번호들을 지정합니다.
예를 들어 이 서버의 첫 U-Net 실험에서 입력 기울기 두 조건을 별도 시드에서 확인하는 명령은 다음과 같습니다.

```bash
optimize-cudnn engine-finalist --validation-dir runs/unet-tree \
  --operations 22 29 --seed 1739 --output-dir runs/unet-two
```

이 번호는 해당 실험 안에서만 의미가 있습니다. 다른 실험에 적용할 때는 연산 식별자와 텐서 크기, 엔진 설정을 먼저 확인하세요.

### 재확인에서 반복해서 빨랐던 조건만 자동으로 모으기

서로 다른 시드로 같은 조합 주변을 재측정한 뒤 각 파일에서 시간 변화율 중앙값이 음수이고
측정 쌍의 80% 이상에서 빨랐던 조건들의 교집합을 고를 수 있습니다. 실험에 사용하지 않은 시드로 다시 학습합니다.
이 선택 기준은 탐색을 돕는 경험적인 기준입니다. 통계적 유의성을 보장하지 않습니다.

```bash
optimize-cudnn engine-ablate --validation-dir runs/unet-tree --seed 1733 \
  --output runs/unet-tree/check1.json --step-pairs 5
optimize-cudnn engine-ablate --validation-dir runs/unet-tree --seed 1738 \
  --output runs/unet-tree/check2.json --step-pairs 5
optimize-cudnn engine-finalist --validation-dir runs/unet-tree \
  --from-ablation runs/unet-tree/check1.json runs/unet-tree/check2.json \
  --win-fraction 0.8 --seed 1739 --output-dir runs/unet-consistent
```

## 어떤 교체가 도움이 되는지 확인하기

`engine-ablate`는 탐색에서 고른 학습 비교용 조합의 각 조건을 하나씩 뒤집습니다.
후보에 포함된 조건은 끄고, 빠진 조건은 켭니다. 기본 시드는 학습 검증에 사용한 마지막 시드의 다음 값입니다.
최대 네 개의 이웃 조합이 같은 기준 조합과 비교됩니다. 각 쌍에서 교체를 켠 시간과 끈 시간으로
`100 × (켜짐 / 꺼짐 - 1)`을 계산하고 중앙값을 보고합니다. 음수이면 교체가 빨랐습니다.
다른 조건과의 상호 작용 때문에 이 비율들을 더해서 모델 전체의 개선 폭을 예측할 수 없습니다.
여러 조건을 비교하면 우연히 매번 빨라 보이는 경우도 생깁니다. 별도 시드로 다시 확인하세요.

예제 CSV의 `inferred_modules`는 기본 프로파일의 텐서 크기, 합성곱 설정, 호출 수를 이용해 추정한 표시용 이름입니다.
실제 교체에는 전체 연산 식별자와 엔진 설정이 사용됩니다.

## 탐색 범위

트리는 한 조건당 기본 엔진과 사전 검증된 대체 설정 하나를 비교합니다. 한 번의 탐색에서 모든 엔진과 모든 조합을 전수 조사하지 않습니다.
검증된 다른 후보를 원하면 `survey-tune`에서 같은 `--state`와 새 `--output`을 지정하고 `--rank 2` 등을 사용합니다.
이 순위는 별도 입력으로 다시 검증한 묶음별 우승 후보 중 순위입니다. 해당 순위가 없는 조건은 생략됩니다.
탐색 대상은 현재 지원하는 2차원 합성곱의 순전파와 두 가지 역전파입니다. 같은 결과가 다른 모델과 입력에서 유지되는지는 다시 측정해야 합니다.

## 새 모델 추천을 위한 학습 데이터

```bash
python examples/export_engine_learning.py runs/unet-forest runs/unet-first \
  runs/mobile-forest --output runs/comparisons.jsonl
python examples/evaluate_transfer.py runs/comparisons.jsonl
```

첫 명령은 GPU 없이 비교 기록을 읽습니다. 결과 파일은 새 경로로 지정하세요.
별도 학습 폴더에 복사된 탐색 로그는 중복으로 내보내지 않으므로 원래 탐색 폴더도 지정합니다.
한 행에는 고정한 교체들의 문맥과 추가한 교체, 기본 또는 기존 조합과의 쌍별 시간, 개선 방향과 개선 폭이 들어갑니다.
두 곳을 함께 바꾼 측정은 조합 전체에 대한 한 행입니다. 개별 엔진의 효과로 쪼개지 않습니다.

* `scope=step`은 한 배치를 반복한 측정입니다. `scope=training`은 별도 전체 학습의 시드별 비교입니다.
  이 둘은 각각 다른 예측 대상으로 다룹니다. 같은 측정 기준을 공유하는 행들은 서로 관련됩니다.
* `target.log_speedup`은 기준 시간과 교체 시간의 비율에 자연로그를 취한 값으로 양수이면 개선입니다.
  회귀는 이 값, 분류는 `target.faster`를 예측할 수 있습니다. 실제 학습 결과에는 품질 변화와 탈락 이유도 있습니다.
* 두 번째 명령은 NumPy를 사용한 작은 릿지 회귀 예시입니다. 같은 환경에서 모델별로 전수조사 한 번씩을 입력합니다.
  매번 한 모델 전체를 평가용으로 빼고 나머지로 훈련합니다. 연산 방향, 엔진과 세부 설정, 텐서 크기, 작업 메모리를 사용합니다.
  평가 모델의 측정 시간이나 순위는 입력에서 제외합니다. `direction_accuracy`는 속도 변화 방향을 맞힌 비율입니다.
  `correlation`은 예측한 개선 폭과 측정한 개선 폭의 피어슨 상관계수입니다.
* 예시에서 모델 이름이 같으면 한 그룹으로 봅니다. 비슷한 모델의 변형이 여럿이라면 먼저 계열별로 묶으세요.
  실제 활용 시에는 GPU, 입력 크기와 배치, 버전이 다른 조건도 따로 평가해야 합니다.
  예측값으로는 탐색 출발점이나 방문 순서를 추천하고, 적용 전에 실제 속도와 테스트 품질을 다시 검증하세요.
