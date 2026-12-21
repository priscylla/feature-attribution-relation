"""Matched H3a/H3b comparison of the two attribution targets (M8 review): estimates of both
targets on the identical intersection of eligible instances; minimums; originals kept."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from farel.analysis.estimands import class_adjusted
from farel.analysis.inputs import InputError
from farel.analysis.specs import AnalysisConfig
from farel.analysis.stage import _target_comparison_local

CFG = AnalysisConfig()
STEP = 7


def _frames(n: int = 80, seed: int = 0, prob_nan: tuple[int, ...] = (),
            logit_nan: tuple[int, ...] = (), y=None):
    rng = np.random.default_rng(seed)
    ids = np.arange(100, 100 + n)
    y = np.array([i % 2 for i in range(n)]) if y is None else np.asarray(y)
    z = rng.normal(0, 3, n)
    ev = pd.DataFrame({"step": STEP, "_instance_id": ids, "y": y, "abs_logit": np.abs(z),
                       "true_class_logit": np.where(y == 1, z, -z)})
    fa_l = rng.uniform(0, 1, n)
    fa_p = np.clip(fa_l + rng.normal(0, 0.1, n), 0, 1)
    fa_l[list(logit_nan)] = np.nan
    fa_p[list(prob_nan)] = np.nan  # degenerate probability-target vectors
    lg = pd.DataFrame({"step": STEP, "_instance_id": ids, "fa_k3__cc": fa_l})
    pr = pd.DataFrame({"step": STEP, "_instance_id": ids, "fa_k3__cc": fa_p})
    return lg, pr, ev


def _cw(a, x, y):
    return next(e for e in class_adjusted(a, x, y, CFG.min_class)
                if e["estimator"] == "class_weighted")


def test_matched_estimates_use_the_identical_intersection():
    lg, pr, ev = _frames(prob_nan=(0, 3, 10), logit_nan=(5,))
    df = _target_comparison_local(lg, pr, ev, "run-x", STEP, CFG)
    r = df[df.estimand == "h3a"].iloc[0]
    assert (r.n_logit_eligible, r.n_probability_eligible, r.n_matched) == (79, 77, 76)
    assert (r.n_logit_only, r.n_probability_only) == (3, 1)
    keep = ~np.isin(np.arange(80), (0, 3, 10, 5))
    e = ev[keep]
    exp_l = _cw(lg.fa_k3__cc[keep].to_numpy(), e.abs_logit.to_numpy(), e.y.to_numpy())["r"]
    exp_p = _cw(pr.fa_k3__cc[keep].to_numpy(), e.abs_logit.to_numpy(), e.y.to_numpy())["r"]
    assert r.logit_matched == exp_l and r.probability_matched == exp_p
    assert r.difference == exp_p - exp_l
    # originals: each target on its own eligible set (differ from the matched ones here)
    ok_l = np.isfinite(lg.fa_k3__cc)
    orig_l = _cw(lg.fa_k3__cc[ok_l].to_numpy(), ev.abs_logit[ok_l].to_numpy(),
                 ev.y[ok_l].to_numpy())["r"]
    assert r.logit_original == orig_l and r.logit_original != r.logit_matched
    assert set(df.estimand) == {"h3a", "h3b"} and (df.checkpoint == "primary").all()


def test_identical_eligibility_gives_matched_equal_to_original():
    lg, pr, ev = _frames()
    df = _target_comparison_local(lg, pr, ev, "run-x", STEP, CFG)
    assert (df.logit_matched == df.logit_original).all()
    assert (df.probability_matched == df.probability_original).all()


@pytest.mark.parametrize(("n_drop", "defined"), [(50, True), (51, False), (80, False)])
def test_matched_instance_minimum(n_drop, defined):
    # n = 80, drop n_drop instances from the probability target -> n_matched = 80 - n_drop
    lg, pr, ev = _frames(prob_nan=tuple(range(n_drop)))
    df = _target_comparison_local(lg, pr, ev, "run-x", STEP, CFG)
    r = df.iloc[0]
    assert r.n_matched == 80 - n_drop
    if defined:
        assert np.isfinite(r.logit_matched) and r.logit_matched_status == "ok"
    else:
        assert np.isnan(r.logit_matched) and np.isnan(r.probability_matched)
        assert r.logit_matched_status == "undefined: n_matched < 30"
        assert np.isnan(r.difference)


def test_insufficient_class_counts_after_matching():
    # 40 instances, class 1 has 12; degenerate probability vectors remove 5 of class 1
    y = np.array([1] * 12 + [0] * 28)
    lg, pr, ev = _frames(n=40, y=y, prob_nan=(0, 1, 2, 3, 4))
    df = _target_comparison_local(lg, pr, ev, "run-x", STEP, CFG)
    r = df[df.estimand == "h3b"].iloc[0]
    assert r.n_matched == 35 and r.n_matched_class1 == 7 and r.n_matched_class0 == 28
    assert np.isnan(r.logit_matched) and "class 1" in r.logit_matched_status
    assert np.isfinite(r.logit_original)  # 12 class-1 instances on the logit's own set
    assert "class 1" in r.probability_original_status


def test_duplicated_keys_are_refused():
    lg, pr, ev = _frames()
    with pytest.raises(InputError, match="duplicated"):
        _target_comparison_local(lg, pd.concat([pr, pr.iloc[:1]]), ev, "run-x", STEP, CFG)
