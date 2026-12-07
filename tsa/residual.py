"""One fixed correction per series, trained on lagged residuals of the fixed training fit."""
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor


def lag_features(residuals, levels):
    return [residuals[-1], float(np.mean(residuals)), levels[-1] - levels[-2]]


class ResidualBooster:
    def __init__(self, features, actual, baseline):
        self.features = np.asarray(features, dtype=float)
        self.actual = np.asarray(actual, dtype=float).copy()
        self.baseline = np.asarray(baseline, dtype=float)
        self.model = GradientBoostingRegressor(
            loss="squared_error", n_estimators=30, learning_rate=0.05,
            max_depth=1, min_samples_leaf=2, random_state=0,
        )
        self.model.fit(self.features, self.actual - self.baseline)

    def predict(self, features):
        return self.model.predict(features)
