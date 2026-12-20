# optimize-cudnn 사용법

RTX 2080 Ti처럼 이미 보유한 GPU에서 현재 학습할 모델에 맞는 cuDNN 설정을 고르는 도구입니다. PyTorch의 공개 설정, cuDNN 9의 휴리스틱 모드, 개별 연산 그래프의 엔진을 각각 비교할 수 있습니다. [서버 측정 결과](benchmarks/README.md)에서 버전과 입력별 차이를 볼 수 있습니다.

## 설치

CUDA를 지원하는 PyTorch와 이에 맞는 torchvision이 있는 가상환경에서 실행합니다. 저장소에 SSH로 접근할 수 있다면 다음 한 줄로 설치할 수 있습니다.

```bash
python -m pip install 'optimize-cudnn[bench] @ git+ssh://git@github.com/cotton-ahn/optimize-cudnn.git'
```

저장소를 내려받았다면 루트에서 `python -m pip install '.[bench]'`로 설치할 수 있습니다. PyPI에는 아직 배포하지 않았습니다. 패키지 설치만으로 시스템 라이브러리나 다른 Python 프로세스의 동작이 바뀌지는 않습니다.

## 대형 입력과 다중 출발점 탐색

[실험 계획과 재시작 방법](campaign.md)에서 이전 10개 입력의 엔진 후보, 큰 이미지 15개 입력 조건,
[GPT·ViT·LSTM 비교](sequence.md)를 선택할 수 있습니다. 저장소 루트에서
`python -m examples.campaign scale --saved`를 실행하면 GPU를 사용하지 않고 계획만 표시합니다.

## 여러 버전에서 모은 후보를 내 GPU에서 다시 측정하기

0.4.0의 [46개 버전 조사 기록과 압축 DB](benchmarks/history/README.md)에는 MobileNetV3 Small과 U-Net에서 추출한 142개 합성곱 조건이 있습니다. 각 연산에 대해 과거 버전의 추천 순위, PyTorch가 실제 선택한 엔진, 엔진별 조절값 범위를 보관합니다.

아래는 저장소 루트에서 실행하는 예입니다. 먼저 CUDA 지원 PyTorch, torchvision, cuDNN 헤더와 C++17 컴파일러가 필요합니다. CUDA 12.6 환경을 가정했습니다. 다른 CUDA 버전에서는 해당 환경에 맞는 헤더를 설치하세요.

```bash
python -m pip install '.[bench,frontend]' 'nvidia-cuda-nvcc-cu12==12.6.*'
mkdir -p runs
(cd docs/benchmarks/history && sha256sum -c SHA256SUMS)
xz -dc docs/benchmarks/history/survey.sqlite3.xz > runs/published.sqlite3
optimize-cudnn engine-capture --model mobilenet_v3_small --shape 32x32 \
    --batch-size 128 --precision fp16 --download --output runs/local.json
optimize-cudnn survey-tune --baseline runs/local.json --database runs/published.sqlite3 \
    --state runs/local-timings.sqlite3 --output runs/winners.json --probe-engines
optimize-cudnn survey-report --database runs/published.sqlite3 \
    --winners runs/winners.json --output runs/origins.json
optimize-cudnn engine-validate --candidates runs/winners.json --model mobilenet_v3_small \
    --shape 32x32 --batch-size 128 --precision fp16 --output-dir runs/mobile-check
optimize-cudnn engine-run --engine-db runs/mobile-check/validated.json --stats runs/used.json -- train.py
```

마지막 명령의 `train.py`에 실제 학습 파일을 지정합니다. 커스텀 모델도 해당 연산의 크기, 메모리 배치, 정밀도, 연산 방향, 합성곱 속성과 실행 환경 등이 맞으면 재사용할 수 있습니다. 일치하지 않는 연산은 PyTorch 기본 경로로 진행합니다. `used.json`의 `executions`와 `failures`로 실제 교체 횟수와 실패 횟수를 확인하세요. `validated.json`의 `summary.status`가 `keep_default`라면 교체할 설정이 없으므로 기존 학습 명령을 사용하세요.

### 모델 전체 학습 시간으로 엔진 조합 고르기

[여러 cuDNN 버전의 누락 검사와 새 모델 추천](transfer.md)에서 연산별 추천과 실제 학습 기록을
별도 DB에 모으고 처음 보는 모델에서 검증하는 방법을 설명합니다.

`engine-validate --strategy tree`로 [트리 탐색](tree.md)을 실행할 수 있습니다.
기본 설정과 모든 후보를 켠 조합에서 시작해, 매 분기에서 연산 조건 하나를 바꾼 조합과 유지한 조합을 비교합니다.
`--strategy forest`는 여러 출발점에서 독립적으로 탐색하고 한 곳과 두 곳을 바꾸는 조합을 전부 잽니다.
`--strategy sparse --max-swaps 3`은 한 곳, 두 곳, 세 곳을 교체하는 조합만 전수조사합니다.
SSH에서는 `python examples/search_status.py runs/my-search`로 저장된 진행 상황을 볼 수 있습니다.
비교하는 시간은 모델의 순전파, 역전파, 가중치 갱신을 합친 시간입니다.
개별 호출과 레이어의 5% 기준을 건너뜁니다. 마지막에 3에폭 학습으로 속도와 테스트 성능을 확인합니다.
`engine-ablate`로 다른 교체들을 고정하고 연산 하나씩 켰을 때와 껐을 때의 차이를 다시 잴 수 있습니다.

### 기본 방식인 `--strategy screen`의 엔진 선별 기준

1. `survey-tune`과 `engine-tune`은 같은 연산을 CUDA Graph에 여러 번 기록해 GPU에서 연속 실행합니다. 세 묶음의 호출당 시간 중앙값을 비교하고 일반 실행과 그래프 재실행 모두 수치를 검사합니다. 그래프 캡처를 지원하지 않는 설정은 `capture_unsupported`로 기록합니다. 이전 버전의 측정 캐시는 GPU 시간에 호출 대기가 섞일 수 있어 재사용하지 않습니다. 과거 버전의 추천 DB는 계속 쓸 수 있습니다.
2. `engine-validate`는 실제 PyTorch 호출에서 기존 설정 A와 교체 설정 B를 ABBA와 BAAB 순서로 번갈아 측정합니다. 기본 6라운드 중 4회 이상 두 타이머에서 모두 빨라야 하고, GPU 이벤트 시간과 동기화된 실제 경과 시간 각각의 속도비 중앙값이 1.05 이상이어야 합니다.
3. 모델의 같은 배치, 가중치와 난수 상태로 4쌍을 프로파일링합니다. 같은 레이어의 같은 단계에서 입력과 필터 기울기 등을 한꺼번에 바꾸지 않습니다. 실제 커널 시간으로 4쌍 중 3쌍 이상 빨라지고 중앙값 기준 속도비 1.05 이상인 후보를 남깁니다. 같은 연산을 공유하는 레이어 중 중앙값이 느려진 곳이 있으면 제외합니다.
4. 새 프로세스에서 시드 4개로 각각 기본 설정과 교체 설정을 3에폭씩 학습합니다. 각 시드에서 먼저 실행하는 쪽은 기본·교체·교체·기본 순입니다. 모든 시드에서 학습 시간 합계가 더 짧고 테스트 정확도 또는 평균 IoU 하락이 1%p 이내여야 합니다. 교체 오류나 실행 증거 누락도 탈락 사유입니다. `--trials`, `--epochs`, `--min-speedup`, `--min-training-speedup`, `--quality-tolerance`로 조건을 바꿀 수 있습니다.

검증은 모델·입력 크기·배치별로 새 디렉터리에 실행합니다. `operators.json`과 `layers.json`에는 각 연산의 통과 여부가 있고, `screened.json`은 학습 비교용 후보이며, `validated.json`은 최종 판정입니다. 여러 모델이 같은 그래프를 쓰더라도 전체 학습 효과는 모델마다 다시 확인하세요. [RTX 2080 Ti와 cuDNN 9.29 실험](benchmarks/validation/README.md)

먼저 `survey-tune`은 과거 기록에 있는 일치 후보 전부를 현재 GPU에서 시험합니다. `--probe-engines`는 대상 버전의 각 엔진에서 첫 설정값도 시험합니다. `--exhaustive`를 추가하면 기록된 설정 범위를 조합 수가 적은 순으로 계속 탐색합니다. 이 두 옵션은 DB에 대상 빌드의 설정 범위가 있어야 합니다. 다른 버전에서는 두 옵션 없이도 과거 후보를 재시험할 수 있습니다.

큰 범위는 수조 개가 넘을 수 있습니다. `--exhaustive --max-chunks 100`으로 나누어 실행하거나 중단한 후 같은 명령으로 재개할 수 있습니다. `--chunk-size`는 한 번에 기본 엔진과 함께 비교하는 수입니다. 과거 추천 목록의 후보 수를 제한하지 않습니다. 중단하면 커밋되지 않은 마지막 묶음만 다시 실행합니다. 자세한 수집 절차와 사용자 모델 추가 방법은 [다중 버전 조사 안내](survey.md)를 참고하세요.

## 연산별 엔진을 한 번 탐색하고 다른 학습에서도 재사용하기

0.3.0부터 Linux의 cuDNN 9에서 일반 PyTorch Conv2d 학습의 순전파, 입력 gradient, 필터 gradient를 따로 처리합니다. 실행 조건이 같은 연산은 모델 이름이 달라도 재사용합니다. C++17 컴파일러와 cuDNN 및 CUDA 헤더가 필요합니다. 아래는 CUDA 12.6 환경 예시입니다.

```bash
python -m pip install '.[bench,frontend]' 'nvidia-cuda-nvcc-cu12==12.6.*'
args=(--model mobilenet_v3_small --shape 32x32 --batch-size 128 --precision fp16)
optimize-cudnn engine-capture "${args[@]}" --download --output runs/default.json
optimize-cudnn engine-capture "${args[@]}" --search --output runs/search.json
optimize-cudnn engine-tune --baseline runs/default.json --proposals runs/search.json \
  --max-candidates 48 --explore-limit 12 --repeats 24 --output runs/engines.json
optimize-cudnn engine-run --engine-db runs/engines.json --engine-min-speedup 1.10 \
  --stats runs/usage.json -- train.py
```

다른 cuDNN 환경에서 얻은 캡처 파일을 `--proposals` 뒤에 공백으로 구분해 추가할 수 있습니다. 모든 후보를 현재 환경에서 다시 만들어 계산 결과와 속도를 확인합니다. `--explore-limit`은 휴리스틱 밖에서 엔진 번호와 세부 설정을 직접 조합할 후보 수입니다. 기본값 0이면 직접 조합을 생략합니다. 탐색 시간은 별도로 저장하며, 연산별 성능 비교에서 제외합니다. 한 연산을 지정하려면 `--signature`에 고유한 해시 앞부분을 넣습니다.

`--engine-min-speedup 1.10`은 기본 연산 시간과 후보 시간의 비율이 1.10 이상인 항목만 씁니다. 이 값을 생략하면 더 빠르고 검증을 통과한 모든 후보를 씁니다. 실행 가능한 설정은 설치한 cuDNN에 따라 다릅니다. 실험에 사용한 [엔진 파일과 보고서](benchmarks/replay/README.md)를 참고하세요.

다음 두 줄을 **torch를 불러오기 전**에 넣어도 됩니다.

```python
import optimize_cudnn
session = optimize_cudnn.enable("runs/engines.json", min_speedup=1.10)
```

매번 경로를 지정하지 않으려면 `optimize-cudnn engine-install --engine-db runs/engines.json --engine-min-speedup 1.10`으로 현재 GPU와 라이브러리 조합에 해당하는 사용자 설정을 교체합니다. 그 뒤에는 `optimize_cudnn.enable()` 또는 `optimize-cudnn engine-run -- train.py`로 사용할 수 있습니다. 평소의 `python train.py` 동작은 패키지 설치만으로 바뀌지 않습니다.

세션당 한 GPU를 사용하고 cuDNN 설정을 유지하세요. 처음 실행할 때 작은 C++ 모듈을 컴파일하고 PyTorch의 기본 실행 계획과 저장된 대체 계획을 준비합니다. 이후에는 후보별 속도 탐색을 하지 않습니다. 모르는 연산은 원래 방식으로 실행합니다. `session.stats()`의 `prepared`는 준비한 계획 수이고 `executions`가 실제로 대체 실행에 성공한 횟수입니다. `failures`와 `errors`도 확인하세요. 일반 eager 학습에서 검증했고 CUDA Graph, torch.compile, 분산 학습, Attention 엔진 직접 대체는 검증 범위 밖입니다.

`bench --engine-db 파일명 --engine-trace`로 학습을 측정하고 `engine-report`로 시드별 3에폭 총시간, 2~3에폭 평균, 테스트 지표와 실제 적용 횟수를 비교할 수 있습니다. [전체 사용 순서](engines.md)에 반복 측정 명령어가 있습니다.

## 모델 단위 설정을 비교하는 기존 방식

```bash
optimize-cudnn info
optimize-cudnn list
optimize-cudnn tune --model resnet18 --shape 32x32 --batch-size 128 \
  --precision fp16 --download --workers 2 --output-dir runs/my-resnet --activate
optimize-cudnn run --model resnet18 --shape 32x32 --batch-size 128 \
  --precision fp16 -- train.py
```

마지막 명령의 `train.py`는 사용자 학습 스크립트입니다. 모델 이름, 입력 크기, 배치, 정밀도와 GPU를 실제 학습 조건에 맞게 지정하세요. `--precision fp16`은 프로필 검색에 쓰이며 스크립트 자체의 정밀도는 직접 설정해야 합니다. `python train.py`로 시작하면 패키지 적용을 건너뜁니다.

`summary.md`에서 에폭별 시간과 테스트 지표, 선택 및 탈락 사유를 확인할 수 있습니다. `report.json`에는 전체 비교표, 레이어별 커널, 측정한 경우 엔진 설정도 들어 있습니다. `profile.json`에는 통과한 정책만 남습니다. `--activate`는 측정한 항목을 사용자 프로필에 반영합니다. 별도 파일로 관리하려면 `--activate`를 생략하고 실행 시 `--profile-file runs/my-resnet/profile.json`을 지정하세요.

## 모델, 배치와 입력 크기

| 모델 | 데이터셋 | 평가 |
|---|---|---|
| ResNet18, MobileNetV3 Small, 작은 ViT | CIFAR-100 | Top-1 정확도 |
| 작은 GPT | WikiText-2 | 단어 단위 perplexity, 작을수록 좋음 |
| U-Net | Oxford-IIIT Pet | 경계 픽셀을 제외한 전경·배경 평균 IoU |

이미지는 학습 전에 크기를 바꿔 캐시하고 언어 모델은 훈련 데이터에서만 어휘를 구성합니다. 입력 전송, 데이터 로더, 첫 알고리즘 탐색을 포함한 학습 시간을 측정합니다. 테스트셋 평가는 학습 후 수행하고 커널 프로파일링은 별도 스텝에서 수행합니다.

```bash
optimize-cudnn suite --model unet --shape 96x96 --shape 160x160 \
  --batch-size 16 --batch-size 32 --devices cuda:0 cuda:1 \
  --max-vram-fraction 0.85 --cuda-step-timing --download \
  --output-dir runs/pet --resume
optimize-cudnn analyze runs/pet --output runs/pet-report.json \
  --markdown runs/pet.md --write-profile runs/pet-profile.json
```

`suite`에서 모델과 크기를 생략하면 기본 조합을 실행합니다. 한 조건의 정책들은 같은 GPU에서 측정하며 시드마다 프로세스를 새로 시작합니다. VRAM 제한은 PyTorch 할당기 기준입니다. CUDA 컨텍스트나 별도 라이브러리에는 추가 공간이 필요합니다. 사용자 모델은 [예제](../examples/custom_model.py)처럼 `Workload`를 반환하는 함수를 만들어 추가할 수 있습니다.

## 휴리스틱과 엔진 확인

Linux, cuDNN 9, C++17 컴파일러와 해당 CUDA 헤더가 필요합니다. CUDA 12.6의 예입니다.

```bash
python -m pip install 'nvidia-cuda-nvcc-cu12==12.6.*'
optimize-cudnn tune --model unet --shape 96x96 --batch-size 32 \
  --precision fp16 --policy heuristic-a --policy heuristic-b \
  --engine-trace --download --output-dir runs/native
```

기본 모드와 A·B가 같은 엔진을 쓰는 경우가 있습니다. 네이티브 정책은 모든 시드에서 실제 모드 변경과 공통 그래프의 엔진 또는 세부 설정 변경이 관측돼야 적용할 수 있습니다. 모드 변경은 해당 프로세스에 한정되며 cuDNN의 모든 경로를 가로채지는 못합니다. 기존 PyTorch의 실행 계획 캐시 때문에 새 프로세스에서 시작해야 합니다.

같은 연산을 다른 버전에서 측정했다면 [재탐색 예제](../examples/retune_conv.py)로 후보를 현재 환경에서 다시 만들고 참조 출력과 비교할 수 있습니다. 개별 엔진의 빠른 실행만으로 학습 설정을 변경하지 않습니다.

## 버전 비교

```bash
optimize-cudnn matrix plan --discover --output runs/plan.json
optimize-cudnn matrix run --discover --suite --cuda 12.6 \
  --cudnn bundled --cudnn 9.29.0.40 --output-dir runs/matrix -- \
  --model unet --shape 96x96 --batch-size 32 --precision fp16 \
  --policy heuristic-a --policy heuristic-b --engine-trace --download
optimize-cudnn analyze runs/matrix --output runs/matrix-report.json \
  --markdown runs/matrix.md --write-profile runs/matrix-profile.json
```

전체 버전 비교는 `--cuda`와 `--cudnn` 필터를 생략합니다. PyTorch 2.5 이상을 대상으로 현재 Python과 플랫폼에 맞는 안정 버전 휠을 찾습니다. 라이브러리 메타데이터가 맞아도 드라이버나 GPU 지원 때문에 실패할 수 있으므로 실행 전후 실제 로드된 경로와 버전을 확인합니다. 환경 복제와 휠 저장에 큰 디스크 공간이 필요합니다. 같은 명령에서 구분자 `--` 앞에 `--resume-manifest <기존 manifest.json 경로>`를 추가하면 중단된 행부터 다시 진행합니다.

선택된 다른 환경을 쓰려면 `run` 명령의 스크립트 구분자 앞에 `--matrix-manifest <경로> --matrix-cell <1부터 시작하는 번호>`를 추가하세요. 직접 만든 매니페스트와 실행 환경만 사용하세요. 기존 설치의 cuDNN 파일을 덮어쓰지 않습니다.

## 적용 기준과 해석

- 기본 기준은 전체 데이터셋, 3에폭, 짝지은 시드 2개 이상, 총시간 중앙값 기준 1.05배 이상이며 각 시드의 시간이 증가하지 않아야 합니다.
- 각 시드의 정확도와 mIoU 하락은 1%p 이내, perplexity 증가는 상대값 1% 이내로 제한합니다. 짧은 학습의 품질 검사는 최종 수렴을 보장하지 않습니다.
- 측정된 조합이 없거나 조건이 달라지면 기본 정책을 유지합니다. GPU와 드라이버, PyTorch, CUDA, cuDNN 빌드, 기본 백엔드 설정을 비교합니다. 변경된 모델에는 다시 측정한 이름이나 플러그인을 사용하세요.
- 큰 버전 탐색에서 테스트셋으로 정책까지 고르면 선택 편향이 생길 수 있습니다. 실제 배포 전에는 별도 검증 데이터와 더 긴 학습으로 다시 확인하는 편이 좋습니다.
