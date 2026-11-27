"""Четыре рисунка и сравнение гибрида, SA и PL."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from functions import get_function
from run import one_line, run_once, stats


IMG = Path(__file__).resolve().parent / "img"
METHODS = {"hybrid": "Гибрид", "sa": "Только SA", "pl": "Только PL"}


def grid(tf, n=151):
    """Сетка для рисунков, за пределами замера оптимизатора."""
    x1, x2 = np.meshgrid(*(np.linspace(*b, n) for b in tf.bounds))
    f = np.apply_along_axis(tf, 0, np.stack([x1, x2]))
    return x1, x2, f


def save(fig, name):
    fig.savefig(IMG / name, dpi=155)
    plt.close(fig)


def plot_contour(tf, res, x1, x2, f):
    fig, ax = plt.subplots(figsize=(6.4, 5.25), layout="constrained")
    cs = ax.contourf(x1, x2, f, levels=30, cmap="viridis")
    fig.colorbar(cs, ax=ax, label="f")
    rec = res["records"]
    ax.plot(rec[:, 0], rec[:, 1], color="white", lw=1.4, alpha=0.9, label="Рекорды")
    marks = ("o", "^", "s", "X")
    colors = ("#ffcf63", "#ff9a6b", "#ffb5de", "#a9eeff")
    for (nfe, name, pts), mark, color in zip(res["snapshots"], marks, colors):
        ax.scatter(pts[:, 0], pts[:, 1], s=55, c=color, marker=mark,
                   edgecolor="black", lw=0.6, label=f"{name}, NFE {nfe}")
    ax.set(xlabel="x₁", ylabel="x₂", title=f"{tf.title}. Рекордные точки и положение SA")
    ax.legend(fontsize=8, loc="upper right")
    ax.set_aspect("equal")
    save(fig, "contour.png")


def plot_convergence(tf, res):
    fig, ax = plt.subplots(figsize=(7, 4.1), layout="constrained")
    e = np.maximum(np.array(res["history"]) - tf.f_star, 1e-12)
    ax.semilogy(np.arange(1, len(e) + 1), e, lw=1.5, color="#284c78",
                label="Лучшая ошибка")
    switches = res["switches"]
    pairs = list(zip(switches[::2], switches[1::2]))
    for i, (enter, leave) in enumerate(pairs):
        if i in (0, len(pairs) // 3, 2 * len(pairs) // 3):
            ax.axvline(enter[0], color="#aa613b", ls="--", lw=1.1,
                       label="SA → PL (три шага)" if i == 0 else None)
            ax.axvline(leave[0], color="#5e9692", ls=":", lw=1.1,
                       label="PL → SA (те же шаги)" if i == 0 else None)
    ax.axhline(tf.eps * max(1, abs(tf.f_star)), color="#a53553", ls="-.",
               lw=1, label="Порог успеха")
    ax.set(xlabel="Число вычислений f", ylabel="Ошибка f − f*", title="Сходимость гибрида")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.23)
    save(fig, "convergence.png")


def plot_box(tf, series):
    fig, ax = plt.subplots(figsize=(7, 4.1), layout="constrained")
    data = [np.log10(np.maximum([row["e"] for row in rows], 1e-12))
            for rows in series.values()]
    ax.boxplot(data)
    ax.set_xticks(range(1, len(data) + 1), [METHODS[k] for k in series])
    ax.axhline(np.log10(tf.eps), color="#a53553", ls="--", label="Порог успеха")
    ax.set(ylabel="lg нормированной ошибки", title="Гибрид и отдельные компоненты")
    ax.legend(fontsize=8)
    save(fig, "boxplot.png")


def plot_surface(tf, x1, x2, f):
    fig = plt.figure(figsize=(6.5, 4.7), layout="constrained")
    ax = fig.add_subplot(projection="3d")
    ax.plot_surface(x1, x2, f, cmap="viridis", lw=0)
    ax.set(xlabel="x₁", ylabel="x₂", zlabel="f", title=f"{tf.title}. Поверхность функции")
    save(fig, "surface.png")


def experiment(tf, runs=30, nfe=10_000):
    """Одинаковые зёрна и бюджет, один прогрев на метод вне замера."""
    series = {}
    for mode in METHODS:
        run_once(tf, 1, nfe, mode)  # прогрев
        row, result = run_once(tf, 1, nfe, mode)
        if mode == "hybrid":
            first = result
        series[mode] = [row] + [run_once(tf, seed, nfe, mode)[0]
                                for seed in range(2, runs + 1)]
    return series, first


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--func", default="ackley")
    ap.add_argument("--runs", type=int, default=30)
    ap.add_argument("--nfe", type=int, default=10_000)
    a = ap.parse_args()
    if a.runs < 1:
        ap.error("Число запусков должно быть положительным")
    tf = get_function(a.func)
    IMG.mkdir(exist_ok=True)
    series, res = experiment(tf, a.runs, a.nfe)
    print(one_line(series["hybrid"][0]))
    x1, x2, f = grid(tf)
    plot_surface(tf, x1, x2, f)
    plot_contour(tf, res, x1, x2, f)
    plot_convergence(tf, res)
    plot_box(tf, series)
    for mode, rows in series.items():
        print(METHODS[mode], stats(rows))
    print("Рисунки сохранены в img/")


if __name__ == "__main__":
    main()
