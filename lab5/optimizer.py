"""Вариант 5. Имитация отжига и метод ломаных на случайном направлении."""

from __future__ import annotations

import numpy as np

DEFAULTS = dict(
    initial_points=8,
    line_nfe=16,
    line_grid=5,
    r=1.5,
    line_eps=1e-8,
    q=0.98,
    cooling_length=600,
    radius_share=0.35,
)


class Budget:
    """Учёт вычислений, лучшей точки и истории. Используйте self.eval вместо f."""

    def __init__(self, f, bounds, max_nfe, constraints=None, penalty=1e6):
        self.f, self.max_nfe = f, max_nfe
        self.lo = np.array([b[0] for b in bounds], dtype=float)
        self.hi = np.array([b[1] for b in bounds], dtype=float)
        self.constraints = list(constraints or [])
        self.penalty = penalty
        self.nfe = 0
        self.best_x, self.best_f = None, np.inf
        self.history, self.switches, self.snapshots = [], [], []
        self.records = []

    @property
    def left(self) -> int:
        return self.max_nfe - self.nfe

    def clip(self, x):
        return np.clip(x, self.lo, self.hi)

    def violation(self, x):
        return sum(max(0.0, g(x)) for g in self.constraints)

    def eval(self, x) -> float:
        """Значение со штрафом за нарушение ограничений; inf, если бюджет исчерпан."""
        if self.nfe >= self.max_nfe:
            return np.inf
        x = self.clip(np.asarray(x, dtype=float))
        self.nfe += 1
        fx = float(self.f(x))
        v = self.violation(x)
        val = fx + self.penalty * v
        if v == 0 and fx < self.best_f:
            self.best_f, self.best_x = fx, x.copy()
            self.records.append(self.best_x.copy())
        self.history.append(self.best_f)
        return val

    def stage(self, name):
        self.switches.append((self.nfe, name))

    def snap(self, name, points):
        self.snapshots.append((self.nfe, name, np.array(points, dtype=float).copy()))

    def result(self):
        x = self.best_x if self.best_x is not None else (self.lo + self.hi) / 2
        return {"x": x, "f": self.best_f, "nfe": self.nfe, "history": self.history,
                "switches": self.switches, "snapshots": self.snapshots,
                "records": np.array(self.records)}


def line_end(B, x, u, radius):
    """Оставляет направление единичным и находит конец допустимого луча."""
    u = u.copy()
    outward = ((x <= B.lo) & (u < 0)) | ((x >= B.hi) & (u > 0))
    u[outward] *= -1
    wall = np.where(u > 0, B.hi, B.lo)
    distances = np.full(len(x), np.inf)
    np.divide(wall - x, u, out=distances, where=u != 0)
    return u, min(radius, float(np.min(distances)))


def broken_line(B, x, fx, u, end, limit, p):
    """Минимизирует g(t)=f(x+t*u) на [0,end]. В t=0 значение уже известно."""
    if end <= 0:
        return x, fx
    # Известная точка t=0 строит ломаную. Соседа выбираем среди новых точек.
    t = [0.0]
    g = [fx]
    for ti in np.linspace(0, end, min(p["line_grid"], limit + 1))[1:]:
        t.append(float(ti))
        g.append(B.eval(x + ti * u))

    while len(t) - 1 < limit:
        left, right = np.array(t[:-1]), np.array(t[1:])
        gl, gr = np.array(g[:-1]), np.array(g[1:])
        width = right - left
        slope = np.max(np.abs(gr - gl) / width)
        if slope == 0:
            # Значения на сетке равны. Делим самый длинный интервал пополам.
            i = int(np.argmax(width))
            new_t = (left[i] + right[i]) / 2
        else:
            L = p["r"] * slope
            low = (gl + gr) / 2 - L * width / 2
            i = int(np.argmin(low))
            if min(g) - low[i] < p["line_eps"]:
                break
            new_t = (left[i] + right[i]) / 2 - (gr[i] - gl[i]) / (2 * L)
        if not left[i] < new_t < right[i]:
            break
        t.insert(i + 1, float(new_t))
        g.insert(i + 1, B.eval(x + new_t * u))

    j = 1 + int(np.argmin(g[1:]))
    return B.clip(x + t[j] * u), g[j]


def accept(delta, T, rng):
    """Критерий Метрополиса из указаний."""
    return delta <= 0 or rng.random() < np.exp(-delta / T)


def optimize(f, bounds, max_nfe=10_000, seed=None, constraints=None, **params):
    """Гибрид по умолчанию. mode='sa' и mode='pl' нужны для сравнения."""
    p = {**DEFAULTS, **params}
    mode = p.get("mode", "hybrid")
    if mode not in ("hybrid", "sa", "pl"):
        raise ValueError("mode: hybrid, sa или pl")
    if max_nfe < 1:
        raise ValueError("Бюджет должен быть положительным")
    B = Budget(f, bounds, max_nfe, constraints)
    if np.any(B.hi <= B.lo):
        raise ValueError("У координат должен быть ненулевой диапазон")
    rng = np.random.default_rng(seed)

    use_pl = mode != "sa"
    use_sa = mode != "pl"
    initial = min(p["initial_points"], max_nfe)
    starts = [(x, B.eval(x)) for x in rng.uniform(B.lo, B.hi, size=(initial, 2))]
    x, fx = min(starts, key=lambda pair: pair[1])
    values = [v for _, v in starts]
    T0 = max(max(values) - min(values), np.finfo(float).eps)
    radius0 = p["radius_share"] * min(B.hi - B.lo)
    n_search = B.left

    B.snap("старт", [x])
    checkpoints = iter((initial + n_search // 3, initial + 2 * n_search // 3))
    checkpoint = next(checkpoints, max_nfe)
    while B.left:
        # Сохраняем форму охлаждения при любом бюджете и стоимости шага.
        cool = p["q"] ** (p["cooling_length"] * (B.nfe - initial) / n_search)
        T = T0 * cool
        if use_pl:
            angle = rng.uniform(0, 2 * np.pi)
            radius = radius0 * cool if use_sa else np.linalg.norm(B.hi - B.lo)
            u, end = line_end(B, x, np.array([np.cos(angle), np.sin(angle)]), radius)
            before = B.nfe
            if use_sa:
                B.stage("SA → PL")
            limit = min(p["line_nfe"], B.left)
            y, fy = broken_line(B, x, fx, u, end, limit, p)
            if use_sa:
                B.stage("PL → SA")
            if B.nfe == before:
                y = rng.uniform(B.lo, B.hi)
                fy = B.eval(y)
        else:
            radius = radius0 * cool
            y = B.clip(x + rng.normal(0, radius, size=2))
            fy = B.eval(y)

        delta = fy - fx
        taken = accept(delta, T, rng) if use_sa else delta <= 0
        if B.nfe >= checkpoint and checkpoint < max_nfe:
            B.snap("шаг на отрезке" if use_pl else "шаг отжига", [x, y])
            checkpoint = next(checkpoints, max_nfe)
        if taken:
            x, fx = y, fy

    B.snap("конец", [x])
    return B.result()
