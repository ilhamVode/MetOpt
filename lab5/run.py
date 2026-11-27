"""Запуск варианта 5 и расчёт статистики."""

import argparse
import json
import time

import numpy as np

from functions import get_function
from optimizer import optimize


class BudgetExceeded(BaseException):
    pass


class CountedF:
    """Считает вызовы функции снаружи оптимизатора."""

    def __init__(self, tf, max_nfe):
        self.tf = tf
        self.max_nfe = max_nfe
        self.nfe = 0

    def __call__(self, x):
        self.nfe += 1
        if self.nfe > self.max_nfe:
            raise BudgetExceeded("Превышен бюджет")
        if np.any(x < self.tf.lower) or np.any(x > self.tf.upper):
            raise ValueError("Точка вне прямоугольника")
        return self.tf(x)


def run_once(tf, seed, nfe, mode="hybrid"):
    """Измеряет время и проверяет результат отдельным вызовом f."""
    cf = CountedF(tf, nfe)
    start = time.perf_counter()
    res = optimize(cf, list(tf.bounds), max_nfe=nfe, seed=seed,
                   constraints=tf.constraints, mode=mode)
    elapsed = time.perf_counter() - start
    x = res["x"]
    fx = tf(x)
    if res["nfe"] != cf.nfe:
        raise ValueError("Внутренний и внешний счётчики не совпали")
    feasible = tf.is_feasible(x)
    if feasible and not np.isclose(fx, res["f"], rtol=1e-12, atol=1e-12):
        raise ValueError("Значение f не прошло независимый пересчёт")
    e = tf.error(fx)
    return {"func": tf.name, "mode": mode, "seed": seed,
            "x1": float(x[0]), "x2": float(x[1]), "f": fx, "e": e,
            "success": bool(e <= tf.eps and feasible and elapsed <= 60),
            "nfe": cf.nfe, "time_s": elapsed}, res


def stats(rows):
    """Считает показатели серии запусков."""
    f = np.array([row["f"] for row in rows])
    t = np.array([row["time_s"] for row in rows])
    log_e = np.log10(np.maximum([row["e"] for row in rows], 1e-12))
    q1, q3 = np.percentile(log_e, [25, 75])
    successes = sum(row["success"] for row in rows)
    return dict(best=float(f.min()), median=float(np.median(f)), worst=float(f.max()),
                successes=successes, sr=successes / len(rows), A=float(np.median(log_e)),
                Q=float(q3 - q1), T=float(np.median(t)), mean_time=float(t.mean()),
                mean_nfe=float(np.mean([row["nfe"] for row in rows])))


def one_line(row):
    x1, x2 = row["x1"], row["x2"]
    status = "успех" if row["success"] else "порог не достигнут"
    return (f"seed={row['seed']}  x = ({x1:.9g}, {x2:.9g})  f(x) = {row['f']:.10g}  "
            f"NFE = {row['nfe']}  время = {row['time_s']:.4f} с  {status}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--func", default="ackley")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--nfe", type=int, default=10_000)
    ap.add_argument("--runs", type=int, default=1)
    ap.add_argument("--mode", choices=("hybrid", "sa", "pl"), default="hybrid")
    a = ap.parse_args()
    if a.runs < 1:
        ap.error("Число запусков должно быть положительным")
    tf = get_function(a.func)
    if a.runs > 1:
        run_once(tf, a.seed, a.nfe, a.mode)  # прогрев
    rows = []
    for seed in range(a.seed, a.seed + a.runs):
        row, _ = run_once(tf, seed, a.nfe, a.mode)
        rows.append(row)
        print(one_line(row))
    if a.runs == 1:
        print("JSON:", json.dumps(rows[0], ensure_ascii=False))
        return
    summary = stats(rows)
    print("| Лучшее f | Медиана f | Худшее f | Доля успехов | Среднее время, с | Среднее NFE |")
    print("|---|---|---|---|---|---|")
    print(f"| {summary['best']:.6g} | {summary['median']:.6g} | {summary['worst']:.6g} | "
          f"{summary['sr']:.2f} | {summary['mean_time']:.4f} | {summary['mean_nfe']:.0f} |")
    print("JSON:", json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
