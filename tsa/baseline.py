"""Forecasts use absolute, one-based observation positions."""
from abc import ABC, abstractmethod
from dataclasses import dataclass
from numbers import Integral

import numpy as np

from .series import Frequency, Series


@dataclass(frozen=True)
class Decomposition:
    trend: np.ndarray
    seasonal: np.ndarray
    fitted: np.ndarray
    residual: np.ndarray


class TimeSeriesAnalytics(ABC):
    @abstractmethod
    def fit(self, history):
        """Learn from a history vector only."""

    @abstractmethod
    def analyze(self) -> Decomposition:
        """Decompose the fitted history."""

    @abstractmethod
    def predict(self, position: int, *, use_boosting=False) -> float:
        """Forecast an absolute observation position after the fitted origin."""


class FourierBaseline(TimeSeriesAnalytics):
    """OLS intercept + time + Fourier pairs; period is measured in observations."""
    default_period = None

    def __init__(self, *, period=None, harmonics=None):
        self.period = self.default_period if period is None else period
        if self.period is not None and (not isinstance(self.period, Integral) or self.period < 2):
            raise ValueError("period must be an integer >= 2")
        if harmonics is None:
            harmonics = min(3, self.period // 2) if self.period else 0
        if not isinstance(harmonics, Integral) or harmonics < 0:
            raise ValueError("harmonics must be a nonnegative integer")
        if harmonics and (self.period is None or harmonics > self.period // 2):
            raise ValueError("Set a period and use at most floor(period/2) harmonics")
        self.harmonics = harmonics
        self._coef = None

    def _design(self, t):
        columns = [np.ones_like(t), t]
        for k in range(1, self.harmonics + 1):
            angle = 2 * np.pi * k * t / self.period
            columns.append(np.cos(angle))
            if 2 * k != self.period:
                columns.append(np.sin(angle))
        return np.column_stack(columns)

    def fit(self, history):
        y = np.asarray(history, dtype=float)
        if y.ndim != 1 or not np.isfinite(y).all():
            raise ValueError("Expected a finite history vector")
        design = self._design(np.arange(len(y)))
        if len(y) < design.shape[1]:
            raise ValueError("History too short for this model")
        coef, _, rank, _ = np.linalg.lstsq(design, y, rcond=None)
        if rank != design.shape[1]:
            raise ValueError("History cannot identify all coefficients")
        self._coef = coef
        self._history = y.copy()
        self._booster = None
        return self

    def _require_fit(self):
        if self._coef is None:
            raise RuntimeError("Call fit(history) first")

    @property
    def coefficients(self):
        """Fitted coefficients in design-column order (intercept, slope, Fourier terms)."""
        self._require_fit()
        return self._coef.copy()

    def analyze(self):
        self._require_fit()
        x = self._design(np.arange(len(self._history)))
        trend = x[:, :2] @ self._coef[:2]
        seasonal = x[:, 2:] @ self._coef[2:]
        fitted = trend + seasonal
        return Decomposition(trend, seasonal, fitted, self._history - fitted)

    def fit_residual_booster(self):
        """Learn the fitted training residual at i from observations strictly before i."""
        from .residual import ResidualBooster, lag_features

        self._require_fit()
        if len(self._history) < 7:
            raise ValueError("Need three lag observations and at least four training targets")
        parts = self.analyze()
        features = [lag_features(parts.residual[i-3:i], self._history[i-2:i])
                    for i in range(3, len(self._history))]
        self._booster = ResidualBooster(features, self._history[3:], parts.fitted[3:])
        return self._booster

    def forecast(self, horizon, *, use_boosting=False):
        """Forecast the entire horizon from the fixed training origin."""
        self._require_fit()
        if not isinstance(horizon, Integral) or horizon < 1:
            raise ValueError("horizon must be a positive integer")
        n = len(self._history)
        baseline = self._design(np.arange(n, n + horizon)) @ self._coef
        if not use_boosting:
            return baseline
        from .residual import lag_features

        booster = self._booster if self._booster is not None else self.fit_residual_booster()
        residuals = self.analyze().residual[-3:].tolist()
        levels = self._history[-2:].tolist()
        forecasts = []
        for value in baseline:
            row = lag_features(residuals[-3:], levels[-2:])
            correction = float(booster.predict([row])[0])
            forecasts.append(value + correction)
            residuals.append(correction)
            levels.append(forecasts[-1])
        return np.asarray(forecasts)

    def predict(self, position, *, use_boosting=False):
        """Forecast an absolute, one-based position using only the fitted history."""
        self._require_fit()
        if not isinstance(position, Integral) or position <= len(self._history):
            raise ValueError("Position must be strictly after training history")
        return float(self.forecast(position - len(self._history), use_boosting=use_boosting)[-1])


class DailyAnalytics(FourierBaseline):
    default_period = 7


class WeeklyAnalytics(FourierBaseline):
    default_period = 4


class MonthlyAnalytics(FourierBaseline):
    default_period = 12


class QuarterlyAnalytics(FourierBaseline):
    default_period = 4


class YearlyAnalytics(FourierBaseline):
    default_period = 5


_BY_FREQUENCY = {
    Frequency.DAILY: DailyAnalytics, Frequency.WEEKLY: WeeklyAnalytics,
    Frequency.MONTHLY: MonthlyAnalytics, Frequency.QUARTERLY: QuarterlyAnalytics,
    Frequency.YEARLY: YearlyAnalytics, Frequency.OTHER: FourierBaseline,
}


def model_for(series: Series, **options) -> FourierBaseline:
    return _BY_FREQUENCY[series.frequency](**options)
