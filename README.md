# 다리 동작 분류: Front Kick · Backward Heel Kick · Side Leg Lift

MediaPipe 3D 키포인트로 춤 영상 속 세 가지 다리 동작을 분류합니다. 정면 카메라에서는 앞차기와 뒤꿈치 차기가 둘 다 "발이 위로 올라감"으로 보여 헷갈리는데, 비슷한 동작의 혼동을 줄이는 과정을 실험으로 보여 줍니다.

- 보고서: (E-class 제출)
- 결과 요약: 아래 [결과 요약](#4-결과-요약) 표, `results/summary.csv`

## 1. 설치

Python 3.10 환경을 씁니다.

```bash
conda create -n final_action python=3.10 -y
conda activate final_action
pip install -r requirements.txt
```

모든 경로는 이 폴더 기준의 상대경로입니다. 명령은 **이 폴더(README.md가 있는 곳)에서** 실행하세요.

## 2. 폴더 구조

```
final/
├─ README.md
├─ requirements.txt
├─ scripts/                      실행하는 코드 (순서대로)
│  ├─ p1_extract_keypoints.py    영상 → 3D 키포인트 (영상이 필요해서 재현할 때는 건너뜀)
│  ├─ p2_create_dataset.py       키포인트 → 학습/검증 데이터셋 (영상 단위 분할)
│  ├─ p3_train.py                학습
│  ├─ evaluate.py                테스트 평가 (혼동 행렬, 리포트)
│  ├─ p4_predict.py              키포인트나 영상으로 예측해서 보여 주기 (데모)
│  ├─ run_experiments.py         실험 12개를 한 번에 실행 (p2 → p3 → evaluate)
│  ├─ cross_validate.py          영상을 하나씩 빼고 검증 (E12)
│  ├─ compare_models.py          CNN과 GRU를 시드 10개로 비교 (최종 모델을 정한 근거)
│  ├─ analyze_failure.py         틀린 원인 확인
│  └─ make_figures.py            보고서 그림
├─ utils/                        여러 스크립트가 같이 쓰는 코드
│  ├─ common.py                  키포인트 읽기, 구간 자르기, 전처리, 모델(MLP/CNN/GRU)
│  └─ metrics.py                 혼동 행렬, F1
├─ tools/                        라벨링 보조 도구와 제출용 데모 편집 (영상이 필요, 재현에는 안 씀)
├─ data/
│  ├─ youtube_urls.csv           학습·검증 영상 출처와 이름
│  ├─ segments.csv               동작 구간 라벨, 라벨 기준, 제외 이유
│  ├─ video_speed.csv            영상 배속
│  ├─ extraction_log.csv         영상별로 사람이 검출된 프레임 수
│  ├─ raw_keypoints/mixed/       학습·검증 키포인트 12개 (번호_유튜브ID.npz)
│  └─ test_keypoints/mixed/      테스트 키포인트 (직접 촬영, 학습·검증에 안 씀)
├─ checkpoints/<실험>/           학습된 모델 (실험 12개 × 시드 3개)
└─ results/
   ├─ summary.csv                실험별 테스트 결과
   ├─ cross_val*.csv · compare_models.csv · failure_analysis.txt
   ├─ figures/                   보고서 그림
   └─ <실험>/                    시드별 혼동 행렬, 학습 곡선, 구간별 예측
```

영상은 개인정보와 저작권 때문에 올리지 않았습니다. 키포인트가 있으므로 p2부터 전부 재현됩니다.

## 3. 실행 순서

재실행 순서는 **p1_2 → p2 → p3 → p4**입니다. 키포인트가 이미 있어서 영상 추출(p1)은 건너뜁니다.

| 순서 | 하는 일 | 명령 |
|---|---|---|
| p1_2 후처리 | 위치·크기·방향 맞추기, 좌우 반전 | p2에 합쳤습니다 (`--normalize --mirror`). 따로 실행할 파일은 없습니다 |
| p2 데이터셋 | 30프레임 창, 영상 단위 분할 | `python scripts/p2_create_dataset.py --name norm_mirror --normalize --mirror` |
| p3 학습 | 최종 모델(1D-CNN) 학습 | `python scripts/p3_train.py --data norm_mirror --model cnn --exp E4_cnn --seed 0` |
| 평가 | 테스트 점수와 혼동 행렬 | `python scripts/evaluate.py --exp E4_cnn` |
| p4 예측 | 데모 (영상 없이 실행) | `python scripts/p4_predict.py --show` |

### 학습과 평가 (전체 재현, Apple M2 CPU에서 약 2분)

```bash
python scripts/run_experiments.py          # 실험 12개 전부
python scripts/run_experiments.py E0 E4    # 기본 MLP와 최종 모델만
python scripts/cross_validate.py           # E12: 영상을 하나씩 빼고 검증 (약 4분)
python scripts/compare_models.py           # CNN과 GRU 비교 (약 13분, 생략 가능)
python scripts/analyze_failure.py          # 실패 원인 확인
python scripts/make_figures.py             # 보고서 그림
```

학습 없이 저장된 모델만 평가하려면 `python scripts/evaluate.py --exp E4_cnn`만 실행합니다.

### 데모 실행

**영상 없이 바로 보기.** 레포에 있는 테스트 키포인트(직접 촬영, 학습에 안 씀)로 막대 사람이 춤추고, 순간마다 예측한 동작과 확신도가 함께 나옵니다.

```bash
python scripts/p4_predict.py --show        # 창을 띄워 재생 (q 로 닫기)
python scripts/p4_predict.py               # 창 없이 MP4 만 저장
```

동작 구간 5개의 정답과 예측이 글자로 출력되고, 영상은 `results/demo/self_popoff_keypoints_E4_cnn.mp4`에 저장됩니다. 라벨이 있는 구간에서 맞으면 초록, 틀리면 빨강, 라벨이 없는 구간은 회색입니다. 화면은 직전 30프레임만 보고 순간마다 예측하므로, 구간 전체를 평균 낸 평가 점수와 다르게 잠깐 틀릴 수 있습니다.

**내 영상으로 보기.** 한 사람의 전신이 나오는 영상을 준비합니다.

```bash
python scripts/p4_predict.py --video 내영상.mp4 --exp E4_cnn --seed 1
```

결과는 `results/demo/<영상이름>_E4_cnn.mp4`에 저장됩니다. 제출한 데모 영상은 `tools/make_demo.py`(시드 1)로 만들었습니다.

### 영상부터 다시 할 때

```bash
python scripts/p1_extract_keypoints.py     # youtube_urls.csv 다운로드 + 키포인트 추출
```

## 4. 결과 요약

테스트 = 직접 촬영한 영상 1개의 동작 5구간, 시드 3개 평균 ± 표준편차. 한 번 틀리면 0.2가 바뀌므로 작은 차이는 의미를 두지 않습니다.

| 실험 | 바꾼 것 | 테스트 정확도 | macro-F1 |
|---|---|---|---|
| E0 | 교수님 베이스라인 MLP, 원본 좌표 | 0.27 ± 0.09 | 0.24 ± 0.16 |
| E1 | E0 + 정규화 | 0.40 ± 0.00 | 0.47 ± 0.00 |
| E2 | E1에서 z 제거 (2D) | 0.40 ± 0.00 | 0.47 ± 0.00 |
| E3 | E1 + 좌우 반전 증강 | 0.87 ± 0.09 | 0.88 ± 0.08 |
| E4 | **E3에서 MLP → 1D-CNN (최종)** | 1.00 ± 0.00 | 1.00 ± 0.00 |
| E5 | E3에서 MLP → GRU | 0.93 ± 0.09 | 0.87 ± 0.18 |
| E7 | E4 + 배속 보정 | 1.00 ± 0.00 | 1.00 ± 0.00 |
| E8 | E4 + 클래스 가중치 | 1.00 ± 0.00 | 1.00 ± 0.00 |
| E9 | E5에서 다리 키포인트만 | 0.33 ± 0.09 | 0.16 ± 0.04 |
| E10 | E5 + 몸 기준 좌표와 다리 방향 특징 | 0.80 ± 0.16 | 0.76 ± 0.17 |
| E11 | E10에서 다리만 | 0.20 ± 0.00 | 0.13 ± 0.00 |
| E13 | E4에서 다리 키포인트만 | 0.40 ± 0.00 | 0.47 ± 0.00 |

### E12. 영상을 하나씩 빼고 검증

테스트가 5구간뿐이라, 학습·검증 영상 12개를 하나씩 빼고 나머지로 학습해 맞히는 검증을 추가했습니다 (58구간 × 시드 3개, 테스트 영상은 쓰지 않음).

| 실험 | 정확도 | macro-F1 |
|---|---|---|
| E0 기본 MLP | 0.89 | 0.88 |
| E3 MLP + 좌우 반전 | 0.92 | 0.92 |
| E4 CNN (최종) | 0.97 | 0.96 |
| E5 GRU | 0.86 | 0.86 |

전체 실험의 값은 `results/cross_val_summary.csv`에 있습니다.

### 해석

- **최종 모델은 E4 (1D-CNN)** 입니다. 처음에는 파라미터가 가장 적은 GRU(E5)로 정했지만, 영상별 검증에서 CNN이 더 높았습니다. 시드 10개 × 학습 길이 3가지로 다시 비교해도 30번 중 29번 CNN이 높고 1번 같아서 바꿨습니다 (`compare_models.py`, 테스트 영상은 쓰지 않음).
- 가장 큰 개선은 **좌우 반전 증강**(E1 0.40 → E3 0.87)입니다. 학습 영상이 대부분 거울모드라 한쪽 발에 쏠려 있었습니다.
- 테스트 만점은 5구간뿐이고 안무가 학습 영상과 같아서 나온 점수라 그대로 믿기 어렵습니다.
- 다리만 쓰면(E9, E11, E13) 직접 촬영 영상에서 크게 떨어집니다. 모델이 다리보다 **팔 모양**에 기대고 있습니다.
- 동작이 없을 때도 셋 중 하나로 답합니다. 데모의 첫 부분에서 가만히 서 있는데 front_kick으로 틀리는 장면을 볼 수 있습니다.
