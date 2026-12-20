# GPT·ViT·LSTM의 연산 경로와 전체 학습 비교

[탐색 스크립트](../examples/sequence_search.py)는 각 입력에서 가능한 구현의 수치 오차와
학습 스텝 시간을 확인한 뒤, 교체 후보 한 개와 기본 설정으로 각각 3에폭씩 네 번 학습합니다.
이 실험에서 바꾸는 것은 PyTorch가 호출하는 어텐션 백엔드, 행렬곱에 전달하는 텐서의 메모리 배치,
LSTM의 입력 순서와 cuDNN 사용 여부입니다. 합성곱 실험에서 얻은 cuDNN 엔진 번호는 사용하지 않습니다.

## 실행

저장소 루트에서 `bench` 의존성을 설치한 환경을 사용하세요. 예시 입력은 배치당 토큰 수와
GPU 메모리 사용량을 확인할 출발점입니다. 아래 명령은 GPU를 실제로 사용합니다.

```bash
python -m examples.sequence_search --model gpt_small --shape 512 --batch-size 16 \
  --precision fp16 --output-dir runs/gpt-512 --screen-only
python -m examples.sequence_search --model gpt_small --shape 512 --batch-size 16 \
  --precision fp16 --output-dir runs/gpt-512 --resume

python -m examples.sequence_search --model vit_tiny --shape 224x224 --batch-size 16 \
  --precision fp16 --output-dir runs/vit-224
python -m examples.sequence_search --model lstm_small --shape 512 --batch-size 16 \
  --precision fp16 --output-dir runs/lstm-512
```

기본 데이터 위치는 `data`입니다. 필요하면 `--data-dir`과 `--download`를 지정할 수 있습니다.
실행할 GPU는 `--device cuda:0`, PyTorch 할당기의 상한은 `--max-vram-fraction 0.85`로 조정합니다.
완료한 탐색을 다시 쓰거나 전체 학습이 중단된 경우 같은 인수에 `--resume`을 더하세요. 탐색 도중
중단됐다면 해당 입력의 탐색을 처음부터 다시 수행합니다. 전체 학습은 시드별로 두 실행과 검증을
모두 마치고 원본 체크섬도 일치하는 쌍만 재사용합니다. 한쪽만 남았거나 검증 기록이 없는 시드는
두 실행 모두 다시 측정합니다. 재시작 시 다른 GPU를 배정받아도 한 쌍은 같은 GPU에서 비교합니다.
실험 중에 코드나 라이브러리를 바꿨다면 새 출력 폴더를 사용하세요.

CPU에서 작은 입력으로 설치와 데이터 로딩을 확인할 수도 있습니다. 아래 명령은 GPU를 사용하지
않으며 데이터 일부만 사용하므로 최종 채택을 허용하지 않습니다.

```bash
CUDA_VISIBLE_DEVICES="" python -m examples.sequence_search \
  --model lstm_small --shape 32 --batch-size 2 --device cpu --precision fp32 \
  --candidate time/default --train-limit 8 --eval-limit 4 --workers 0 \
  --steps 2 --pairs 1 --output-dir runs/lstm-cpu
```

## 후보 범위

| 모델 | 데이터 | 레이아웃 | 백엔드 정책 | 기본 포함 조합 수 |
|---|---|---|---|---:|
| gpt_small | WikiText-2 | default, packed, columns, packed_columns | default, sdpa-math, sdpa-efficient, sdpa-flash, sdpa-cudnn | 20 |
| vit_tiny | CIFAR-100 | default, batch, columns, batch_columns | 위와 동일 | 20 |
| lstm_small | WikiText-2 | default, time | default, cudnn-off | 4 |

- **GPT**의 `packed`는 질의·키·값을 배치, 헤드, 시퀀스, 헤드 차원 순서로 연속 저장해
  인과 어텐션에 전달합니다. 토큰 임베딩과 출력 가중치는 계속 공유합니다.
- **ViT**의 `batch`는 질의·키·값 투영을 배치 우선으로 수행합니다. 잔차 연결의 드롭아웃이
  같은 순서로 난수를 읽도록 출력의 메모리 배치를 보존합니다. 패치는 8×8입니다.
- **columns**는 내부 선형층의 가중치를 열 우선으로 저장합니다. 수학적인 행렬과 출력 헤드는
  그대로 둡니다. 직접 지정하는 것은 행렬곱 입력의 스트라이드이며 cuBLAS 알고리즘 선택은
  시스템에 맡깁니다.
- **LSTM**은 은닉 차원 256의 2층 단방향 언어 모델입니다. `time`은 정수 토큰을 먼저
  시간 우선으로 배치해 연속된 임베딩을 LSTM에 전달합니다. `cudnn-off`는 해당 프로세스의
  cuDNN 사용을 끕니다. CPU에서 이 정책을 사용하면 다른 백엔드로 전환되지 않을 수 있습니다.

백엔드 지원은 GPU와 라이브러리 조합, 입력, 정밀도에 따라 달라집니다. 특정 조합만 확인할 때는
`--candidate packed/default --candidate columns/sdpa-math`처럼 반복 지정합니다.
제한한 목록은 `request.json`에 기록됩니다. 레이아웃은 해당 모델의 모든 대상 층에 함께
적용합니다. 층별로 서로 다른 경로를 섞는 조합이나 CUDA 라이브러리 내부의 모든 알고리즘까지
열거하는 실험은 아닙니다.

## 검증과 읽는 법

1. 기본 모델과 [후보 구현](../examples/sequence_models.py)의 최초 파라미터와 입력·정답이
   일치하는지 확인합니다. 같은 시드의 첫 학습 배치에서 드롭아웃을 잠시 끄고 로짓, 전체 가중치
   기울기, 손실의 상대 오차를 비교합니다. 텐서의 오차는 차이의 L2 노름을 기준값의 L2 노름으로
   나누며 분모는 최소 1e-12입니다. 각 오차의 한도는 FP32 0.0005, FP16 0.02, BF16 0.05입니다.
2. 드롭아웃을 복원한 학습 스텝에서 프로파일러가 관측한 ATen 연산으로 백엔드를 확인합니다.
   강제 요청과 실제 경로가 다르거나 기본 모델에서 백엔드까지 동일하면 별도로 표시합니다.
   메모리 부족, 지원되지 않는 경로 및 실행 오류도 후보별로 기록합니다.
3. 기본과 대체를 기본·대체·대체·기본 순서로 두 묶음 측정합니다. 블록마다 초기값과 시드,
   옵티마이저를 복원하고 준비 2스텝 후 같은 배치의 8스텝을 측정합니다. 묶음별 속도비의
   중앙값으로 유효한 교체 후보 중 1위를 선택합니다. `--pairs`, `--warmup`, `--steps`로
   조정할 수 있습니다. 기본보다 느린 교체 후보도 전체 학습에서 확인합니다.
4. 기본 탐색 시드는 1729입니다. 실제 학습은 1755, 1756, 1757, 1758 시드로 각 설정을
   별도 프로세스에서 실행합니다. 먼저 실행하는 쪽은 기본·교체·교체·기본입니다.
   네 쌍 모두 3에폭 시간이 단축되고 테스트 정확도 또는 토큰 정확도 하락이 1%p 이내여야
   합니다. 언어 모델은 perplexity 상승도 1% 이내여야 합니다. 부분 데이터나 프로파일 실패는
   채택할 수 없습니다.

`screened.json`에는 실제 확인한 연산, 후보별 오차와 측정값이 들어갑니다.
`pairs.json`은 시드별 시간과 평가값을 담고, 각 실행의 원본 JSON에는 주요 커널과
피크 메모리가 포함됩니다. `validated.json`의 `status`가 `accepted`이면 `workload.plugin`과
`workload.policy`에 채택한 설정이 기록됩니다. `keep_default`이면 기본 설정을 유지합니다.
이 출력은 합성곱 재실행용 엔진 DB와 별개입니다. 예를 들어 GPT에서 `packed_columns/default`를
채택한 경우 기존 CLI로 다음과 같이 반복할 수 있습니다.

```bash
python -m optimize_cudnn bench --model gpt_small --plugin examples.sequence_models:gpt_packed_columns \
  --shape 512 --batch-size 16 --precision fp16 --epochs 3 --policy default \
  --output runs/gpt-replay.json
```
