import unittest
from dataclasses import replace

import numpy as np

from tsa import Frequency, Series, model_for
from tsa.evaluation import backtest


class ForecastTests(unittest.TestCase):
    def setUp(self):
        t = np.arange(32)
        self.y = 5 + t * 0.4 + 2 * np.sin(2 * np.pi * t / 4)
        self.series = Series("quarter", Frequency.QUARTERLY, self.y[:24],
                             validation=self.y[24:28], test=self.y[28:])

    def test_components_and_absolute_position(self):
        model = model_for(self.series).fit(self.series.history)
        parts = model.analyze()
        np.testing.assert_allclose(parts.residual, 0, atol=1e-10)
        np.testing.assert_allclose(parts.trend, 5 + 0.4 * np.arange(24))
        self.assertAlmostEqual(model.predict(29), self.y[28])
        with self.assertRaises(ValueError):
            model.predict(24)

    def test_heldout_targets_are_isolated(self):
        changed = replace(self.series, validation=(10000,), test=())
        for s in (self.series, changed):
            model = model_for(s).fit(s.history)
            self.assertAlmostEqual(model.predict(26), self.y[25])
            scores = backtest(s, horizon=3, initial=12)
            self.assertLess(scores["Тренд + гармоника"]["MAE"], 1e-10)

    def test_backtest_uses_only_origin_prefix(self):
        y = self.y[:24].copy()
        y[-1] += 200
        s = replace(self.series, history=y)
        result = backtest(s, horizon=3, initial=21)
        self.assertAlmostEqual(result["Тренд + гармоника"]["MAE"], 200)

    def test_fixed_base_recursive_correction(self):
        y = self.y + np.cos(np.arange(len(self.y)) * 0.8)
        m = model_for(self.series).fit(y[:24])
        booster = m.fit_residual_booster()
        parts = m.analyze()
        np.testing.assert_array_equal(booster.baseline, parts.fitted[3:])
        np.testing.assert_allclose(booster.features[0],
                                   [parts.residual[2], parts.residual[:3].mean(), y[2]-y[1]])
        levels, residuals = list(y[:24]), list(parts.residual)
        base = m.forecast(8)
        hybrid = m.forecast(8, use_boosting=True)
        for j, b in enumerate(base):
            features = [residuals[-1], np.mean(residuals[-3:]), levels[-1]-levels[-2]]
            correction = booster.predict([features])[0]
            levels.append(b + correction)
            residuals.append(correction)
            self.assertAlmostEqual(hybrid[j], levels[-1])
            self.assertAlmostEqual(m.predict(25+j, use_boosting=True), levels[-1])
        changed = replace(self.series, history=y[:24], test=(12345,))
        other = model_for(changed).fit(changed.history)
        np.testing.assert_allclose(hybrid, other.forecast(8, use_boosting=True))
        np.testing.assert_array_equal(m.forecast(8), base)
