"""실험 E0~E11, E13 을 순서대로 실행 (데이터셋 만들기 → 시드 3개 학습 → 테스트 평가).

실험은 '앞 실험에서 본 문제 → 한 가지만 바꿈' 순서로 짜여 있습니다.
(E6 은 직접 촬영 학습 영상이 없어서 실행하지 않았고, E12 는 cross_validate.py 입니다.)

실행:
  python scripts/run_experiments.py            # 전부
  python scripts/run_experiments.py E0 E1      # 일부만
결과 표: results/summary.csv
"""
import sys

import p2_create_dataset as p2
import p3_train as p3
import evaluate

SEEDS = [0, 1, 2]

# (실험 이름, p2 데이터셋 옵션, p3 학습 옵션, 무엇을 한 가지 바꿨는지)
EXPERIMENTS = [
    ("E0_baseline", ["--name", "raw"], ["--model", "mlp"],
     "교수님 베이스라인 그대로 (원본 좌표 30x99, MLP)"),
    ("E1_normalize", ["--name", "norm", "--normalize"], ["--model", "mlp"],
     "E0 대비: 골반 중심·몸통 크기·몸 방향 정규화"),
    ("E2_2d_only", ["--name", "norm_xy", "--normalize", "--features", "xy"], ["--model", "mlp"],
     "E1 대비: 깊이 z 제거 (2D) → 앞/뒤 구분에 z 가 필요한지"),
    ("E3_mirror", ["--name", "norm_mirror", "--normalize", "--mirror"], ["--model", "mlp"],
     "E1 대비: 좌우 반전 증강 (왼발/오른발)"),
    ("E4_cnn", ["--name", "norm_mirror", "--normalize", "--mirror"], ["--model", "cnn"],
     "E3 대비: MLP → 1D-CNN (시간 순서)"),
    ("E5_gru", ["--name", "norm_mirror", "--normalize", "--mirror"], ["--model", "gru"],
     "E3 대비: MLP → GRU (시간 순서)"),
    ("E7_speed_norm", ["--name", "norm_mirror_speed", "--normalize", "--mirror", "--speed-norm"], ["--model", "cnn"],
     "E4 대비: 느린 튜토리얼(0.5~0.75x)을 1배속으로 보간 → 배속 차이가 혼동 원인인지"),
    ("E8_class_weight", ["--name", "norm_mirror", "--normalize", "--mirror"], ["--model", "cnn", "--class-weight"],
     "E4 대비: 손실에 클래스 가중치 → 수가 적은 front_kick/side_lift 를 덜 놓치는지"),
    ("E9_lower_body", ["--name", "norm_mirror_lower", "--normalize", "--mirror", "--features", "lower"], ["--model", "gru"],
     "E5 대비: 하체(다리) 키포인트만 → heel_kick/side_lift 를 다리 방향으로 구분하는지, 팔 동작에 기대는지"),
    ("E10_direction", ["--name", "dir_mirror", "--features", "dir", "--mirror"], ["--model", "gru"],
     "E5 대비: 몸 기준 좌표(매 프레임 회전) + 다리 방향 특징(허벅지 벌림·정강이 뒤/옆) → heel/side 를 방향으로 구분"),
    ("E11_direction_lower", ["--name", "dir_mirror_lower", "--features", "dir_lower", "--mirror"], ["--model", "gru"],
     "E10 대비: 팔을 빼고 다리만 → 방향 특징만으로 heel/side 구분이 되는지"),
    ("E13_cnn_lower", ["--name", "norm_mirror_lower", "--normalize", "--mirror", "--features", "lower"], ["--model", "cnn"],
     "E4 대비: 최종 모델(CNN)도 다리만으로 되는지, 팔 동작에 기대는지 (E9 는 GRU)"),
]


def main(selected):
    built = set()
    for name, data_args, train_args, desc in EXPERIMENTS:
        if selected and not any(name.startswith(s) for s in selected):
            continue
        print(f"\n################ {name}: {desc}")
        data_name = data_args[1]
        if data_name not in built:
            p2.build(p2.parse(data_args))
            built.add(data_name)
        for seed in SEEDS:
            p3.main(p3.parse(["--data", data_name, "--exp", name, "--seed", str(seed)] + train_args))
        evaluate.main(type("A", (), {"exp": name})())


if __name__ == "__main__":
    main(sys.argv[1:])
