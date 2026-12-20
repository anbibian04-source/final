"""CNN(E4)과 GRU(E5) 자세히 비교 → results/compare_models.csv.

왜: 시드 3개로 나온 차이가 우연인지, epoch 설정 때문인지 확인하고 최종 모델을 정하기 위함.
방법: cross_validate.py 와 같은 "영상 하나씩 빼고 검증"을 시드 10개, epoch 15/30/60 으로 반복. 테스트 영상은 쓰지 않음.
      그다음 크기와 예측 시간을 잼 (학습이 다 끝난 뒤 혼자 실행).

실행: python scripts/compare_models.py   (Apple M2 CPU 에서 약 10분)
"""
import sys
from pathlib import Path
import csv
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # utils/ 를 찾기 위해
from utils.common import ROOT, build_model
from cross_validate import run
from run_experiments import EXPERIMENTS

EPOCHS, SEEDS = (15, 30, 60), range(10)


def speed(name, n=3000):
    """창 1개를 예측하는 시간(ms)의 중앙값. 스레드 1개."""
    torch.set_num_threads(1)
    m, x, t = build_model(name, 30, 99, 3).eval(), torch.randn(1, 30, 99), []
    with torch.no_grad():
        for _ in range(n):
            a = time.perf_counter(); m(x); t.append(time.perf_counter() - a)
    return np.median(t[200:]) * 1000


def main():
    exps = [x for x in EXPERIMENTS if x[0] in ("E4_cnn", "E5_gru")]
    jobs = [(f"{n}@{e}", d, list(t) + ["--epochs", str(e)], s) for e in EPOCHS for n, d, t, _ in exps for s in SEEDS]
    with ProcessPoolExecutor(4) as ex:
        rows = [r for out in ex.map(run, jobs) for r in out]
    with open(ROOT / "results" / "compare_models.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["exp", "seed", "video", "start", "end", "true", "pred", "p_true"]); w.writerows(rows)
    for e in EPOCHS:
        A = {n: [np.mean([r[5] == r[6] for r in rows if r[0] == f"{n}@{e}" and r[1] == s]) for s in SEEDS] for n in ("E4_cnn", "E5_gru")}
        vids = sorted({r[2] for r in rows})
        V = {n: [np.mean([r[5] == r[6] for r in rows if r[0] == f"{n}@{e}" and r[2] == v]) for v in vids] for n in A}
        c, g, d = np.array(A["E4_cnn"]), np.array(A["E5_gru"]), np.array(V["E4_cnn"]) - np.array(V["E5_gru"])
        print(f"epoch {e}: CNN {c.mean():.3f}±{c.std():.3f}  GRU {g.mean():.3f}±{g.std():.3f}  "
              f"시드별 CNN 승/무/패 {(c > g).sum()}/{(c == g).sum()}/{(c < g).sum()}  영상별 승/무/패 {(d > 0).sum()}/{(d == 0).sum()}/{(d < 0).sum()}")
    for n in ("mlp", "cnn", "gru"):
        print(n, "파라미터", sum(p.numel() for p in build_model(n, 30, 99, 3).parameters()), f"예측 {speed(n):.3f} ms")


if __name__ == "__main__":
    main()
