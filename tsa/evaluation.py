import numpy as np

from .baseline import model_for
from .series import Series


def errors(actual, predicted):
    y, p = np.asarray(actual, dtype=float), np.asarray(predicted, dtype=float)
    if y.ndim != 1 or y.shape != p.shape or not len(y):
        raise ValueError("Expected equally sized nonempty vectors")
    if not (np.isfinite(y).all() and np.isfinite(p).all()):
        raise ValueError("Metrics require finite observations and predictions")
    residual = y - p
    mse = float(np.mean(residual**2))
    total = np.sum((y - y.mean())**2)
    return {
        "MAE": float(np.mean(abs(residual))),
        "MSE": mse,
        "RMSE": float(np.sqrt(mse)),
        "MAPE": float(100 * np.mean(abs(residual / y))) if np.all(y != 0) else None,
        "R2": float(1 - np.sum(residual**2) / total) if np.any(y != y[0]) else None,
    }


def backtest(series: Series, horizon: int, initial: int, **options):
    """Expanding origins on history. Each target is exactly horizon steps ahead."""
    y = series.history
    if not (1 <= initial <= len(y) - horizon and horizon >= 1):
        raise ValueError("Choose an initial window and horizon within history")
    origins = range(initial, len(y) - horizon + 1)
    actual, last, trend, fourier = [], [], [], []
    for origin in origins:
        prefix, target = y[:origin], origin + horizon
        actual.append(y[target - 1])
        last.append(prefix[-1])
        trend.append(model_for(series, harmonics=0).fit(prefix).predict(target))
        fourier.append(model_for(series, **options).fit(prefix).predict(target))
    return {name: errors(actual, p) for name, p in
            [('Последнее значение', last), ('Линейный тренд', trend), ('Тренд + гармоника', fourier)]}


def compare_corrections(actual, base, hybrid):
    """Scores on the level and on its one-step correction, on identical targets."""
    actual, base, hybrid = map(np.asarray, (actual, base, hybrid))
    target = actual - base
    return {
        "levels": {"Тренд + Фурье": errors(actual, base),
                   "Тренд + Фурье + бустинг": errors(actual, hybrid)},
        "residuals": {"Нулевая поправка": errors(target, np.zeros_like(target)),
                      "Бустинг": errors(target, hybrid - base)},
    }
