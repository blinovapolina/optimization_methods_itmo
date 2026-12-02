"""Генетический алгоритм и покоординатный метод ломаных"""
import operator

import numpy as np


class Evaluation:
    """Общий счётчик вызовов f и журнал строгих улучшений"""

    def __init__(self, function, budget):
        self.function = function
        self.budget = budget
        self.nfe = 0
        self.point = None
        self.value = np.inf
        self.history = []
        self.trajectory = []
        self.stage = "GA"

    def __call__(self, point):
        if self.nfe >= self.budget:
            raise RuntimeError("Бюджет вычислений исчерпан")
        value = float(self.function(point))
        self.nfe += 1
        if not np.isfinite(value):
            raise ValueError("Целевая функция должна возвращать конечные значения")
        if value < self.value:
            self.point = point.copy()
            self.value = value
            self.trajectory.append((self.nfe, self.point, value, self.stage))
        self.history.append(self.value)
        return value


def genetic(evaluate, lower, upper, stop, rng, pop, tournament, alpha,
            mutation, sigma_start, sigma_end, immigrants, elite):
    size = min(pop, stop)
    width = upper - lower
    population = rng.random((size, 2))
    scores = np.array([evaluate(np.clip(lower + p * width, lower, upper)) for p in population])
    while evaluate.nfe < stop:
        elite_ids = np.argsort(scores, kind="stable")[:elite]
        count = min(pop - elite, stop - evaluate.nfe)
        contests = rng.integers(len(population), size=(count, 2, tournament))
        winners = np.argmin(scores[contests], axis=2, keepdims=True)
        parents = population[np.take_along_axis(contests, winners, axis=2)[..., 0]]
        left = parents.min(axis=1)
        right = parents.max(axis=1)
        distance = right - left
        children = left - alpha * distance
        children += rng.random((count, 2)) * (1 + 2 * alpha) * distance

        progress = evaluate.nfe / stop
        sigma = sigma_start * (sigma_end / sigma_start) ** progress
        mask = rng.random((count, 2)) < mutation
        children += rng.normal(0.0, sigma, size=(count, 2)) * mask
        random_children = rng.random(count) < immigrants
        children[random_children] = rng.random((random_children.sum(), 2))
        children = np.clip(children, 0.0, 1.0)

        children_scores = np.array([evaluate(np.clip(lower + p * width, lower, upper)) for p in children])
        scores = np.concatenate((scores[elite_ids], children_scores))
        population = np.vstack((population[elite_ids], children))


def line_search(sample, center, center_value, left, right, quota, reliability, probes):
    """Поиск минимума сечения по адаптивной ломаной Пиявского–Шуберта."""
    nodes = np.unique(np.linspace(left, right, probes))
    nodes = nodes[np.argsort(np.abs(nodes - center), kind="stable")]
    nodes = np.concatenate(([center], nodes[nodes != center][:quota]))
    values = np.array([center_value, *(sample(t) for t in nodes[1:])])
    order = np.argsort(nodes)
    nodes, values = nodes[order], values[order]
    used = len(nodes) - 1
    while used < quota and len(nodes) > 1:
        gaps = np.diff(nodes)
        slopes = np.abs(np.diff(values)) / gaps
        lipschitz = max(reliability * float(slopes.max()), 1e-12)

        delta = (gaps + (values[:-1] - values[1:]) / lipschitz) / 2
        candidates = nodes[:-1] + delta
        bounds = (values[:-1] + values[1:] - lipschitz * gaps) / 2
        valid = (candidates > nodes[:-1]) & (candidates < nodes[1:])
        if not valid.any():
            break
        index = int(np.argmin(np.where(valid, bounds, np.inf)))
        point = candidates[index]
        value = sample(point)
        nodes = np.insert(nodes, index + 1, point)
        values = np.insert(values, index + 1, value)
        used += 1


def coordinate_search(evaluate, lower, upper, rng, line_budget, reliability, probes,
                      first_radius, decay, min_radius):
    """В каждом цикле обновляет x1, затем x2."""
    evaluate.stage = "PL"
    if evaluate.point is None:
        evaluate(rng.uniform(lower, upper))
    width = upper - lower
    cycle = 0
    while evaluate.nfe < evaluate.budget:
        before = evaluate.nfe
        for axis in range(2):
            quota = min(line_budget, evaluate.budget - evaluate.nfe)
            if quota == 0:
                break
            center = evaluate.point.copy()

            def sample(coordinate):
                point = center.copy()
                point[axis] = coordinate
                return evaluate(point)

            if cycle == 0:
                left, right = lower[axis], upper[axis]
            else:
                radius = width[axis] * max(first_radius * decay ** (cycle - 1), min_radius)
                left = max(lower[axis], center[axis] - radius)
                right = min(upper[axis], center[axis] + radius)
            line_search(sample, center[axis], evaluate.value, left, right, quota,
                        reliability, probes)
        if evaluate.nfe == before:
            break
        cycle += 1


def _positive_integer(value, name):
    integer = operator.index(value)
    if integer <= 0:
        raise ValueError(f"{name} должен быть положительным")
    return integer


def optimize(f, bounds, max_nfe=10000, seed=None, constraints=None, **params):
    """Минимизирует f(x) на двумерном прямоугольнике.

    method: 'hybrid' (по умолчанию), 'ga' или 'pl'.
    history[k-1] — лучшее f после k вызовов; switches — NFE окончания ГА.
    trajectory — список (NFE, x, f, этап) для строгих улучшений.
    """
    if constraints is not None and len(constraints):
        raise ValueError("Вариант 3 поддерживает прямоугольные границы")
    max_nfe = min(10000, _positive_integer(max_nfe, "max_nfe"))
    box = np.asarray(bounds, dtype=float)
    if box.shape != (2, 2) or not np.isfinite(box).all():
        raise ValueError("bounds должен содержать две пары конечных чисел")
    lower, upper = box.T
    if np.any(lower >= upper) or not np.isfinite(upper - lower).all():
        raise ValueError("Границы должны задавать интервалы положительной конечной длины")

    method = params.pop("method", "hybrid")
    if method not in ("hybrid", "ga", "pl"):
        raise ValueError("method должен быть hybrid, ga или pl")
    ga_fraction = float(params.pop("ga_fraction", 0.4))
    pop = _positive_integer(params.pop("pop", 48), "pop")
    tournament = _positive_integer(params.pop("tournament", 3), "tournament")
    elite = _positive_integer(params.pop("elite", 2), "elite")
    alpha = float(params.pop("alpha", 0.3))
    mutation = float(params.pop("mutation", 0.25))
    immigrants = float(params.pop("immigrants", 0.08))
    sigma_start = float(params.pop("sigma_start", 0.12))
    sigma_end = float(params.pop("sigma_end", 0.0001))
    line_budget = _positive_integer(params.pop("line_budget", 250), "line_budget")
    probes = _positive_integer(params.pop("probes", 9), "probes")
    reliability = float(params.pop("reliability", 1.25))
    first_radius = float(params.pop("first_radius", 0.25))
    decay = float(params.pop("decay", 0.5))
    min_radius = float(params.pop("min_radius", 1e-5))
    if params:
        raise TypeError("Неизвестные параметры: " + ", ".join(sorted(params)))
    if not (0 < ga_fraction < 1 and elite < pop and np.isfinite(alpha) and alpha >= 0
            and 0 <= mutation <= 1 and 0 <= immigrants <= 1
            and 0 < sigma_end <= sigma_start < np.inf):
        raise ValueError("Некорректные параметры ГА")
    if not (probes >= 2 and 1 < reliability < np.inf
            and 0 < min_radius <= first_radius <= 1 and 0 < decay < 1):
        raise ValueError("Некорректные параметры метода ломаных")

    rng = np.random.default_rng(seed)
    evaluate = Evaluation(f, max_nfe)
    switches = []
    if method in ("hybrid", "ga"):
        stop = max_nfe
        if method == "hybrid" and max_nfe > 1:
            stop = min(max_nfe - 1, max(1, int(ga_fraction * max_nfe)))
        genetic(evaluate, lower, upper, stop, rng, pop, tournament, alpha,
                mutation, sigma_start, sigma_end, immigrants, elite)
    if method != "ga" and evaluate.nfe < max_nfe:
        if method == "hybrid":
            switches.append(evaluate.nfe)
        coordinate_search(evaluate, lower, upper, rng, line_budget, reliability,
                          probes, first_radius, decay, min_radius)
    return {
        "x": evaluate.point,
        "f": evaluate.value,
        "nfe": evaluate.nfe,
        "history": np.asarray(evaluate.history),
        "switches": switches,
        "trajectory": evaluate.trajectory,
    }
