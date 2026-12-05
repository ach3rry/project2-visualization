"""Complete the four original visualization tasks. Keep plotting separate from fitting."""

import numpy as np


# Task #1, slides 43–46 — 2D decision regions
def plot_regions(ax, xx, yy, region, X, y):
    colors = ["#9ecae1", "#fdae6b", "#a1d99b"]      # 蓝、橙、绿
    names = ["setosa", "versicolor", "virginica"]

    # 背景：模型预测的区域
    ax.contourf(xx, yy, region,
                levels=[-0.5, 0.5, 1.5, 2.5],
                colors=colors, alpha=0.35)

    # 在颜色交界处描一条细线，让边界更清楚
    ax.contour(xx, yy, region, levels=[0.5, 1.5],
               colors="k", linewidths=0.7, alpha=0.6)

    # 前景：真实花朵，每个类别画一次
    for k, name in enumerate(names):
        ax.scatter(X[y == k, 0], X[y == k, 1],
                   c=colors[k], edgecolor="k", linewidths=0.4,
                   s=18, label=name)

    # 坐标轴、标题和图例
    ax.set_xlabel("Petal length (cm)")
    ax.set_ylabel("Petal width (cm)")
    ax.set_title("Predicted regions and observed species")
    ax.legend(loc="upper left", fontsize=8)


# Task #1, slides 47–49 — probability maps for each classifier
def plot_probabilities(axes, xx, yy, probabilities, class_names):
    fig = axes[0].figure
    levels = np.linspace(0, 1, 11)          # 0, 0.1, ..., 1.0

    for k, ax in enumerate(axes):
        # 第 k 层：所有格子上“第 k 类”的概率
        im = ax.contourf(xx, yy, probabilities[..., k],
                         levels=levels, cmap="viridis")
        ax.set_title(f"P({class_names[k]})")
        ax.set_xlabel("Petal length (cm)")
        ax.set_ylabel("Petal width (cm)")

    # 三个子图共用一条 0-1 色条
    fig.colorbar(im, ax=axes, label="Predicted probability",
                 ticks=[0, 0.5, 1], shrink=0.9)


# Task #2, slides 50–52 — binary decision plane
def plot_boundary_3d(ax, model, X, y):
    # 平面方程：w2*x2 + w3*x3 + w4*x4 + b = 0
    w2, w3, w4 = model.coef_[0]
    b = model.intercept_[0]

    # 在 (x2, x3) 上铺网格，解出每个格子的 x4
    x2 = np.linspace(X[:, 0].min(), X[:, 0].max(), 30)
    x3 = np.linspace(X[:, 1].min(), X[:, 1].max(), 30)
    X2, X3 = np.meshgrid(x2, x3)
    X4 = -(w2 * X2 + w3 * X3 + b) / w4

    # 只保留落在花朵高度范围内的平面部分
    zmin, zmax = X[:, 2].min(), X[:, 2].max()
    X4 = np.ma.masked_outside(X4, zmin, zmax)

    # 决策平面
    ax.plot_surface(X2, X3, X4, alpha=0.35, color="0.6")

    # 真实花朵
    ax.scatter(X[y == 1, 0], X[y == 1, 1], X[y == 1, 2],
               c="orange", edgecolor="k", s=18, label="versicolor")
    ax.scatter(X[y == 2, 0], X[y == 2, 1], X[y == 2, 2],
               c="green", edgecolor="k", s=18, label="virginica")

    # 坐标轴、标题和图例
    ax.set_xlabel("Sepal width (cm)")
    ax.set_ylabel("Petal length (cm)")
    ax.set_zlabel("Petal width (cm)")
    ax.set_zlim(zmin, zmax)
    ax.set_title("Decision plane where P(virginica) = 0.5")
    ax.legend(loc="upper left", fontsize=8)


# Task #3, slide 53 — probabilities in 3D
def plot_probability_3d(ax, model, X, y):
    # 在三个特征方向上各取一些点，造 11 x 15 x 11 个三维探针
    g2 = np.linspace(X[:, 0].min(), X[:, 0].max(), 11)
    g3 = np.linspace(X[:, 1].min(), X[:, 1].max(), 15)
    g4 = np.linspace(X[:, 2].min(), X[:, 2].max(), 11)
    G2, G3, G4 = np.meshgrid(g2, g3, g4)
    probes = np.c_[G2.ravel(), G3.ravel(), G4.ravel()]

    # 取出 virginica 的概率（classes_ = [1, 2]，所以是第 2 列）
    k = list(model.classes_).index(2)
    q = model.predict_proba(probes)[:, k]

    # 用概率给探针上色，色标固定 0-1
    sc = ax.scatter(probes[:, 0], probes[:, 1], probes[:, 2],
                    c=q, cmap="viridis", vmin=0, vmax=1,
                    s=8, alpha=0.6)

    # 真实花朵用空心圆标出
    ax.scatter(X[y == 1, 0], X[y == 1, 1], X[y == 1, 2],
               facecolors="none", edgecolors="orange", s=20, label="versicolor")
    ax.scatter(X[y == 2, 0], X[y == 2, 1], X[y == 2, 2],
               facecolors="none", edgecolors="green", s=20, label="virginica")

    # 坐标轴、标题、图例和色条
    ax.set_xlabel("Sepal width (cm)")
    ax.set_ylabel("Petal length (cm)")
    ax.set_zlabel("Petal width (cm)", labelpad=8)
    ax.set_title("P(virginica) on a 3D probe grid")
    ax.legend(loc="upper left", fontsize=8)
    ax.figure.colorbar(sc, ax=ax, label="P(virginica)", shrink=0.7, pad=0.1)


# Task #4, slides 54–57 — optional hook for a saved-state extension
def draw_frame(ax, state, grid, shape, X, y, xx=None, yy=None, legend=True):
    # state = (W, b)；grid 是标准化后的 [花瓣长, 花瓣宽]
    W, b = state
    region = (grid @ W + b).argmax(axis=1).reshape(shape)

    # 预测区域（用原始厘米坐标当横纵轴）
    if xx is None:
        xx = grid[:, 0].reshape(shape)
        yy = grid[:, 1].reshape(shape)
    ax.contourf(xx, yy, region,
                levels=[-0.5, 0.5, 1.5, 2.5],
                colors=["#9ecae1", "#fdae6b", "#a1d99b"], alpha=0.35)

    # 位置固定不变的真实花朵
    names = ["setosa", "versicolor", "virginica"]
    colors = ["#9ecae1", "#fdae6b", "#a1d99b"]
    for k, (name, color) in enumerate(zip(names, colors)):
        ax.scatter(X[y == k, 0], X[y == k, 1],
                   c=color, edgecolor="k", linewidths=0.4, s=14, label=name)

    ax.set_xlabel("Petal length (cm)")
    ax.set_ylabel("Petal width (cm)")
    if legend:
        ax.legend(loc="upper left", fontsize=7)
