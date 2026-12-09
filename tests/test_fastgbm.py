import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from pokermodel.fastgbm import FastTrees


def test_matches_sklearn_with_categoricals_and_missing_values():
    rng = np.random.default_rng(0)
    n = 4000
    street = rng.integers(0, 4, n)
    context = rng.integers(0, 8, n)
    numeric = rng.normal(size=(n, 3))
    numeric[rng.random(n) < 0.05, 0] = np.nan
    x = np.column_stack([street, context, numeric])
    y = (street + (numeric[:, 1] > 0) + (context % 3 == 0) + rng.integers(0, 2, n)) % 4
    model = HistGradientBoostingClassifier(max_iter=40, categorical_features=[0, 1], random_state=0).fit(x, y)
    fast = FastTrees(model)
    assert np.abs(fast.predict_proba(x[:500]) - model.predict_proba(x[:500])).max() < 1e-9
    assert np.abs(fast.predict_proba(x[:1]) - model.predict_proba(x[:1])).max() < 1e-9
