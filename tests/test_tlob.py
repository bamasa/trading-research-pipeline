"""Check the plugin contract and temporal isolation on a planted window signal."""

import numpy as np
import pandas as pd
import pytest

from trading_research.models.base import CLASSES
from trading_research.plugins import resolve


def test_tlob_rejects_invalid_attention_width() -> None:
    with pytest.raises(ValueError, match="heads must divide"):
        resolve("model", "tlob", channels=10, heads=4)


def test_tlob_alignment_causality_and_recovery() -> None:
    pytest.importorskip("torch")
    rng = np.random.default_rng(83)
    x = pd.DataFrame(rng.normal(size=(2400, 3)), columns=["driver", "a", "b"])
    hidden = x["driver"].shift().rolling(5).sum().fillna(0)
    y = np.sign(hidden).where(hidden.abs() > 0.8, 0)
    model = resolve(
        "model",
        "tlob",
        window=8,
        channels=16,
        levels=1,
        max_epochs=7,
        batch_size=64,
        learning_rate=0.003,
        device="cpu",
    )
    model.fit(x.iloc[:1800], y.iloc[:1800])
    test = x.iloc[1800:]
    proba = model.predict_proba(test)
    assert model.lookback == 7
    assert model.describe()["heads"] == 4
    assert proba.shape == (len(test), len(CLASSES))
    assert np.isfinite(proba).all()
    np.testing.assert_allclose(proba.sum(axis=1), 1, atol=1e-6)
    np.testing.assert_array_equal(proba[: model.lookback, CLASSES.index(0)], 1)

    for row in (19, 127, 128, 299, len(test) - 1):
        history = test.iloc[row - model.lookback : row + 1]
        np.testing.assert_allclose(model.predict_proba(history)[-1], proba[row], rtol=1e-9)

    changed = test.copy()
    changed.iloc[300:] += 9
    after = model.predict_proba(changed)
    np.testing.assert_allclose(proba[:300], after[:300], atol=1e-6)
    assert not np.allclose(proba[300:], after[300:])

    truth = y.iloc[1800:].to_numpy()
    scored = (np.arange(len(test)) >= model.lookback) & (truth != 0)
    predicted = np.asarray(CLASSES)[proba.argmax(axis=1)]
    assert np.mean(predicted[scored] == truth[scored]) > 0.75
