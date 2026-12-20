"""평가 지표 (scikit-learn 없이 numpy 로 직접 계산).

scikit-learn 은 scipy 를 불러오는데, 일부 macOS 에서 scipy 설치 파일이 import 오류를 내서 직접 구현함.
결과는 sklearn.metrics 의 confusion_matrix / f1_score(average="macro") / classification_report 와 같음.
"""
import numpy as np
import matplotlib.pyplot as plt


def confusion_matrix(y_true, y_pred, labels):
    """행 = 정답, 열 = 예측."""
    idx = {l: i for i, l in enumerate(labels)}
    cm = np.zeros((len(labels), len(labels)), dtype=int)
    for t, p in zip(y_true, y_pred):
        if t in idx and p in idx:
            cm[idx[t], idx[p]] += 1
    return cm


def _prf(cm):
    tp = np.diag(cm).astype(float)
    pred = cm.sum(0).astype(float)
    true = cm.sum(1).astype(float)
    prec = np.divide(tp, pred, out=np.zeros_like(tp), where=pred > 0)
    rec = np.divide(tp, true, out=np.zeros_like(tp), where=true > 0)
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros_like(tp), where=(prec + rec) > 0)
    return prec, rec, f1, true.astype(int)


def f1_score(y_true, y_pred, average="macro"):
    """macro-F1: 정답·예측에 나온 클래스마다 F1 을 구해 평균 (sklearn 기본 동작과 같음)."""
    labels = sorted(set(np.asarray(y_true).tolist()) | set(np.asarray(y_pred).tolist()))
    if not labels:
        return 0.0
    return float(_prf(confusion_matrix(y_true, y_pred, labels))[2].mean())


def classification_report(y_true, y_pred, labels, target_names, zero_division=0):
    cm = confusion_matrix(y_true, y_pred, labels)
    prec, rec, f1, sup = _prf(cm)
    w = max(len(n) for n in target_names + ["weighted avg"])
    lines = [f"{'':>{w}}  precision    recall  f1-score   support", ""]
    for n, p, r, f, s in zip(target_names, prec, rec, f1, sup):
        lines.append(f"{n:>{w}}  {p:9.2f} {r:9.2f} {f:9.2f} {s:9d}")
    total = int(sup.sum())
    acc = np.trace(cm) / total if total else 0.0
    lines += ["", f"{'accuracy':>{w}}  {'':9} {'':9} {acc:9.2f} {total:9d}"]
    lines.append(f"{'macro avg':>{w}}  {prec.mean():9.2f} {rec.mean():9.2f} {f1.mean():9.2f} {total:9d}")
    wt = sup / total if total else np.zeros_like(prec)
    lines.append(f"{'weighted avg':>{w}}  {(prec*wt).sum():9.2f} {(rec*wt).sum():9.2f} {(f1*wt).sum():9.2f} {total:9d}")
    return "\n".join(lines) + "\n"


def plot_confusion(cm, names):
    """혼동 행렬 그림 (행 = 정답, 열 = 예측, 칸 안에 개수)."""
    fig, ax = plt.subplots(figsize=(1.6 + 1.3 * len(names), 1.2 + 1.2 * len(names)))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(names)), names)
    ax.set_yticks(range(len(names)), names)
    ax.set_xlabel("Predicted label"); ax.set_ylabel("True label")
    vmax = cm.max() if cm.size else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > vmax / 2 else "black")
    return ax
