"""Task 4 extension: replay saved classifier states and check confidence calibration."""
import io
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from tasks import draw_frame

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)

EPOCHS = [0, 15, 300]
EPOCH_COLORS = ["#9e9ac8", "#6a51a3", "#3f007d"]   # 浅紫 -> 深紫，避免和物种颜色混淆


def softmax(scores):
    """Turn class scores into probabilities (rows sum to 1)."""
    scores = scores - scores.max(axis=1, keepdims=True)
    exp = np.exp(scores)
    return exp / exp.sum(axis=1, keepdims=True)


def reliability(y_true, probs, edges):
    """Return mean confidence and empirical accuracy for each confidence bin."""
    conf = probs.max(axis=1)
    correct = probs.argmax(axis=1) == y_true
    xs, ys = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (conf >= lo) & (conf < hi)
        if hi == edges[-1]:
            mask |= conf == hi
        if mask.sum() == 0:
            continue
        xs.append(conf[mask].mean())
        ys.append(correct[mask].mean())
    return np.array(xs), np.array(ys)


def main():
    iris = load_iris()
    X, y = iris.data[:, 2:4], iris.target
    train, val = train_test_split(np.arange(len(y)), test_size=.3,
                                  stratify=y, random_state=42)
    scaler = StandardScaler().fit(X[train])

    states = np.load(ROOT / "data" / "learning_states.npz")
    weights, biases = states["weights"], states["biases"]
    hist = np.genfromtxt(ROOT / "data" / "learning_history.csv",
                         delimiter=",", names=True)

    # The saved states take standardized [petal length, petal width].
    xx, yy = np.meshgrid(np.linspace(.6, 7.3, 160),
                         np.linspace(-.1, 2.8, 120))
    grid_raw = np.c_[xx.ravel(), yy.ravel()]
    grid_std = scaler.transform(grid_raw)
    Xval_std = scaler.transform(X[val])

    fig = plt.figure(figsize=(14, 8), layout="constrained")
    gs = fig.add_gridspec(2, 3)

    # Top row: the same flowers, three different saved states.
    for i, epoch in enumerate(EPOCHS):
        ax = fig.add_subplot(gs[0, i])
        draw_frame(ax, (weights[epoch], biases[epoch]), grid_std,
                   xx.shape, X, y, xx=xx, yy=yy, legend=(i == 0))
        probs = softmax(Xval_std @ weights[epoch] + biases[epoch])
        acc = (probs.argmax(axis=1) == y[val]).mean()
        ax.set_title(f"Epoch {epoch} · validation {acc:.1%}",
                     color=EPOCH_COLORS[i])

    # Bottom left: accuracy history from the supplied CSV.
    ax_acc = fig.add_subplot(gs[1, 0:2])
    ax_acc.plot(hist["epoch"], hist["train_accuracy"],
                color="#252525", label="train")
    ax_acc.plot(hist["epoch"], hist["val_accuracy"],
                color="#c51b7d", linestyle="--", label="validation")
    ax_acc.axhline(1 / 3, color="0.75", linestyle=":", linewidth=1)
    for epoch in EPOCHS:
        ax_acc.axvline(epoch, color="0.8", linestyle=":", linewidth=1)

    best = int(np.argmax(hist["val_accuracy"]))
    ax_acc.plot(hist["epoch"][best], hist["val_accuracy"][best],
                marker="*", color="#c51b7d", markersize=10)
    ax_acc.annotate(f"best epoch {int(hist['epoch'][best])}",
                    xy=(hist["epoch"][best], hist["val_accuracy"][best]),
                    xytext=(8, -14), textcoords="offset points",
                    fontsize=8, color="#c51b7d")

    ax_acc.set_xlabel("Epoch")
    ax_acc.set_ylabel("Accuracy")
    ax_acc.set_ylim(0, 1.02)
    ax_acc.set_title("Accuracy across saved states")
    ax_acc.legend(loc="lower right")
    ax_acc.grid(alpha=.3)

    # Bottom right: reliability diagram on the held-out flowers.
    ax_cal = fig.add_subplot(gs[1, 2])
    edges = np.array([1 / 3, 0.6, 0.75, 0.9, 1.0])
    for i, epoch in enumerate(EPOCHS):
        probs = softmax(Xval_std @ weights[epoch] + biases[epoch])
        xs, ys = reliability(y[val], probs, edges)
        ax_cal.plot(xs, ys, marker="o", color=EPOCH_COLORS[i],
                    label=f"epoch {epoch}")
    ax_cal.plot([1 / 3, 1], [1 / 3, 1], "--", color="0.5", label="perfect")
    ax_cal.set_xlim(1 / 3, 1.02)
    ax_cal.set_ylim(0, 1.02)
    ax_cal.set_xlabel("Mean confidence")
    ax_cal.set_ylabel("Empirical accuracy")
    ax_cal.set_title("Confidence calibration (validation)")
    ax_cal.legend(loc="upper left", fontsize=8)
    ax_cal.grid(alpha=.3)

    fig.suptitle("Task 4 · replaying saved states and checking calibration",
                 fontsize=14)
    fig.savefig(OUT / "task4_replay.png", dpi=160)
    plt.close(fig)

    # A short animation of the moving decision regions.
    frames = []
    for epoch in range(0, 301, 5):
        fig, ax = plt.subplots(figsize=(5, 4), layout="constrained")
        draw_frame(ax, (weights[epoch], biases[epoch]), grid_std,
                   xx.shape, X, y, xx=xx, yy=yy, legend=False)
        ax.set_title(f"Epoch {epoch}")
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=90)
        plt.close(fig)
        buf.seek(0)
        frames.append(Image.open(buf).convert("P").copy())

    frames[0].save(OUT / "task4_replay.gif", save_all=True,
                   append_images=frames[1:], duration=120, loop=0)

    # Sanity check against the supplied accuracy history.
    probs = softmax(Xval_std @ weights[300] + biases[300])
    print("epoch 300 validation accuracy:",
          f"{(probs.argmax(axis=1) == y[val]).mean():.4f}")
    print("saved outputs/task4_replay.png and outputs/task4_replay.gif")


if __name__ == "__main__":
    main()
