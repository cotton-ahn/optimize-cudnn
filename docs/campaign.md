# 입력 크기 확장과 엔진 조합 탐색

이 문서는 **다음 실험의 실행 계획과 검증 방법**을 설명합니다. [기존 3에폭 측정](benchmarks/scale/README.md)과 [저장 기록에서 계산한 설정별 진척](benchmarks/scale/knob-progress.json)을 출발점으로 사용합니다. 아래 큰 입력과 새 모델의 GPU 성능은 아직 측정하지 않았습니다.

## GPU 없이 실행 계획 보기

저장소 루트에서 패키지를 설치하거나 `export PYTHONPATH="$PWD/src:$PWD"`를 설정합니다. 다음 명령은 실험표만 읽고 GPU 조회, 데이터 다운로드, 학습, 자동 대기 작업을 시작하지 않습니다.

```bash
python -m examples.campaign scale --saved
python -m examples.campaign large --recommendations
python -m examples.campaign sequence
```

[실험표](../examples/campaign.json)의 각 행은 이름, 모델, 입력, 배치, 선택적인 플러그인 순입니다. `--table my-cases.json`으로 바꿀 수 있습니다. 기존 측정을 재사용하는 `scale`에서는 저장된 이름과 실제 모델·입력·배치·정밀도가 모두 일치해야 합니다. 새 합성곱 모델은 `large`에 넣습니다. `--cases res18-224-b8 res18-320-b8`처럼 명시적으로 선택한 경우에만 그 부분을 실행합니다.

| 실험 묶음 | 대상 | 입력 한 변 또는 문맥 길이 | 배치 |
|---|---|---|---|
| scale | 기존 여섯 모델의 10개 조건 | [지난 실험 그대로](benchmarks/scale/README.md) | 이전과 동일 |
| large | ResNet18 | 96, 224, 320 | 8 |
| large | ResNet34 | 224 | 8 |
| large | ResNet50 | 224, 320 | 32 |
| large | MobileNetV3 Small | 96, 224, 320 | 32 |
| large | SqueezeNet 1.1 | 224 | 32 |
| large, sequence | ViT-Tiny | 224, 384 | 4 |
| large | U-Net | 160, 256, 512 | 4 |
| sequence | 작은 GPT, 2층 LSTM | 각각 128, 256, 512 토큰 | 8 |

`large`는 15개 조건의 합성곱을, `sequence`는 8개 조건에서 [어텐션 백엔드와 텐서 배치, 순환 연산](sequence.md)을 다룹니다. ViT는 같은 입력으로 두 종류의 실험을 따로 합니다. 두 결과를 합친 성능은 별도 검증이 필요합니다.

같은 모델에서 크기가 달라질 때는 배치를 고정했습니다. 예를 들어 기존 ResNet18은 96×96에서 배치 64였으므로 새 비교에는 96×96, 배치 8을 다시 넣었습니다. 224×224는 96×96에 비해 약 5.44배의 픽셀을 처리합니다. 크기별 절감 시간과 비율을 모두 비교하세요.

분류에는 CIFAR-100을 확대해 사용합니다. 리사이즈는 학습 시간 측정 전에 끝납니다. 원본 32×32의 정보량은 그대로이므로 고해상도 데이터에서의 인식 성능까지 추정할 수는 없습니다. 기존 ResNet18·34는 작은 이미지용 첫 합성곱을 유지하며 [ResNet50](../examples/large_images.py)은 7×7 첫 합성곱과 최대 풀링을 사용합니다. 분할에는 Oxford-IIIT Pet, 언어 모델에는 WikiText-2를 사용합니다. 배치 크기는 GPU 메모리 85% 이내를 목표로 한 시작값입니다. 실행 중 메모리 부족 시 임의로 입력이나 배치를 줄이지 않습니다.

## 어디까지 전수조사하는가

1. **버전별 추천**은 [고정 목록](benchmarks/matrix.csv)의 cuDNN 9.1.0.70~9.29.0.40 총 46개 빌드에 대해 A, B, FALLBACK을 조회합니다. 같은 연산 조건·엔진 번호·세부 설정을 하나로 묶습니다. 기존에 41,842개 추천 설정을 모두 시도했습니다.
2. **세부 설정**은 현재 빌드 9.29.0.40이 알려 준 연산·엔진별 설정 범위를 기준으로 셉니다. 각 옵션의 가능한 값을 독립적으로 곱합니다. 조합이 표에 있다고 해서 실행까지 가능한 것은 아닙니다. 아래 수치는 기존 10개 입력의 CPU 재집계입니다.
3. **모델 내 교체 조합**은 각 연산마다 검증된 대체 설정 하나를 두고 기본 설정에서 한 곳 또는 두 곳을 바꾸는 모든 경우를 잽니다. 더 큰 조합은 여러 출발점의 빔 탐색에서 조사합니다. 기존 후보 329개와 이중 교체 7,521개는 입력별 개수를 합한 값입니다.

| 포함할 연산·엔진별 설정 수 | 연산·엔진 쌍 | 이론상 설정 | 이미 시도한 설정 | 정상 측정 |
|---|---:|---:|---:|---:|
| 64개 이하 | 4,234 | 18,659 | 18,659 | 9,390 |
| 256개 이하 | 4,910 | 111,763 | 19,884 | 9,967 |
| 1,024개 이하 | 5,294 | 406,675 | 22,127 | 12,068 |
| 65,536개 이하 | 8,486 | 43,116,987 | 38,869 | 24,807 |
| 전체 | 10,898 | 94,076,959,713,723 | 54,839 | 35,898 |

행은 누적 범위입니다. 첫 행만 전부 순회했습니다. `attempted`에는 휴리스틱 추천이나 엔진별 첫 설정 확인으로 먼저 시도한 조합도 들어갑니다. 과거 버전이 추천한 설정 중 현재 설정 범위와 일치하지 않는 것들은 이 집계에서 분리합니다. 그래서 추천 후보 수와 이 표의 수는 더할 수 없습니다. `visited`는 중간 저장된 순차 탐색 위치까지입니다. `scope_complete`는 선택한 크기 범위, `complete`는 전체 설정의 순회 완료 여부입니다.

기존 402개 조건만 해도 전체 설정 수가 약 94조 개입니다. 모든 GPU를 합해 초당 100만 개씩 처리한다고 가정해도 약 3년입니다. 이 가정은 규모를 설명하기 위한 예시입니다. 전체 순회에서 소요될 실제 시간과 디스크 공간은 지원 여부, 수치 검사 및 측정 비용에 따라 달라집니다.

## GPU 실험을 실행할 때

실행에는 Linux, 데이터셋, [런타임 목록과 실행 환경](survey.md)이 필요합니다. 아래 예시는 `runs/history/runtimes.json`을 사용합니다. 다른 경로는 `--runtimes`로 지정합니다. 기존 46개 빌드의 저장 결과를 쓰는 경우 현재 대상 빌드만 로드합니다. 큰 입력에서 추천을 새로 모을 때는 46개 환경 모두가 필요합니다. 시퀀스 실험은 9.29.0.40 환경만 사용합니다.

**다음 명령은 실제 GPU 작업을 시작합니다.** 명시한 장치들은 현재 프로세스에 보이는 GPU 번호입니다. 시작 전과 작업 단계 경계에서 `nvidia-smi`로 기존 연산 프로세스를 확인합니다. 사용 중인 장치가 발견되면 해당 실행을 거부합니다. 이 검사는 GPU 전용 사용을 보장하지 않습니다. 외부 작업이 중간에 시작할 수 있습니다.

```bash
# 기존 후보를 그대로 사용해 10개 조건의 forest와 전체 학습 검증
python -m examples.campaign scale --saved --execute --devices 0 1 \
  --output-dir runs/scale-forest

# 과거 추천과 각 엔진의 첫 설정을 포함해 256개 이하의 설정 범위를 전부 순회
python -m examples.campaign scale --max-domain-size 256 --execute --devices 0 1 \
  --output-dir runs/scale-256

# 더 큰 입력에서 46개 빌드의 추천 수집, 엔진별 첫 설정 확인, forest, 전체 학습
python -m examples.campaign large --recommendations --execute --devices 0 1 \
  --output-dir runs/large-forest

# GPT, ViT, LSTM의 대체 경로 비교
python -m examples.campaign sequence --execute --devices 0 1 \
  --output-dir runs/sequence
```

합성곱 실험은 `--saved`, `--recommendations`, `--max-domain-size N`, `--exhaustive` 중 하나를 명시합니다. `--max-domain-size N`은 전체 조합 수가 N 이하인 연산·엔진 쌍에서 **모든 설정을 순회**합니다. 큰 엔진에서 앞의 N개만 뽑는 방식과 다릅니다. `--exhaustive`는 상한 없이 전체를 순회합니다. 이 모드에서는 모든 설정을 마쳐야 해당 실행의 forest 단계로 넘어갑니다. 탐색과 별개로 저장 후보를 평가하려면 다른 출력 폴더에서 `scale --saved`를 사용하세요.

`--until tune`은 후보 측정과 누락 검사, `--until forest`는 결승 재측정까지 진행합니다. 같은 명령에서 이 옵션을 빼면 전체 검증까지 이어집니다. 출력 폴더는 실험표와 설정을 고정하고, 완성된 원본과 후보 파일을 대조합니다. 동일 요청을 다시 실행하면 저장 위치부터 재개합니다. 독립적인 설정 변경은 새 출력 폴더를 사용합니다. 단일 연산 DB의 순회 범위를 단계별로 넓히려면 [survey-tune](survey.md)의 같은 `--state`에 더 큰 `--max-domain-size`를 지정하고, 이미 비교한 후보 파일을 보존하려면 별도 `--output`을 사용합니다.

## 진행 상황과 채택 조건

```bash
r=runs/scale-forest
python -m examples.search_status "$r"/targets/*/forest
python -m examples.check_forest "$r"/targets/*/forest
python -m examples.knob_progress --database "$r/archive/survey.sqlite3" \
  --build 9.29.0.40 --baseline "$r"/targets/*/base.json \
  --state "$r"/targets/*/timing.sqlite3 --max-domain-size 256
```

`large`의 추천 DB는 `$r/survey.sqlite3`입니다. `knob_progress`는 저장 DB를 읽기 전용으로 열어 같은 환경·연산·기본 설정끼리만 중복을 제거하고, 저장 위치에 대응하는 실제 시도 기록이 빠지지 않았는지 검사합니다. `--require-scope-complete`를 추가하면 지정 범위가 미완료일 때 종료 코드 1을 반환합니다.

[forest](tree.md)는 기본, 전체, 연산 방향별, 상위 10%, 무작위 20·50·80%에서 출발합니다. 중복 경로는 한 번만 실행합니다. 출발점별 폭 3, 정방향과 역방향 2회 순회, 준비 2스텝 후 4스텝, 두 쌍의 측정 순서가 서로 다른 생존자를 고르면 두 쌍을 추가 측정합니다. 이어서 시드 1799의 다른 학습 배치에서 결승 전체를 12스텝씩 다섯 쌍 재측정합니다. 선택한 조합을 최초 결승의 연산 번호로 매핑하고 원시 시간으로 순위를 재검산합니다.

기본 설정이 가장 빨라도 교체 조합 중 가장 빠른 한 가지를 검증합니다. 검증 시드 1801~1804 각각에서 같은 GPU에 별도 프로세스로 기본과 교체를 3에폭 학습합니다. 네 쌍 모두 빨라지고 테스트 정확도나 평균 IoU 하락이 1%p 이내이며 교체가 정상 실행된 경우에만 `accepted`입니다. [언어 모델](sequence.md)은 토큰 정확도와 perplexity를 함께 확인합니다.

- `plan.json`에는 선택한 입력과 범위가 들어갑니다. `knobs.json`과 `targets/*/forest-coverage.json`은 합성곱의 조사 범위와 완료 여부를 담습니다.
- `targets/*/selection.json`에는 독립 재측정에서 기본 설정의 승리 여부와 검증 후보를 구분해 저장합니다. `targets/*/training/validated.json`에는 검증을 통과한 엔진만 남깁니다.
- `measurements.sqlite3`는 합성곱 실험의 전체 모델 비교 DB입니다. `verdicts.json`은 조건별 결과입니다. 시퀀스 결과는 `targets/*/validated.json`에 따로 저장합니다.
- 한 실험의 후보가 없으면 해당 사실을 기록합니다. 오류가 발생한 경우 일부 완료된 실험만으로 전체 성공을 보고하지 않습니다. 시스템 기본 설정이나 다른 Python 프로세스의 동작은 변경하지 않습니다.
