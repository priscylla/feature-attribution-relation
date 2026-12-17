"""Hashing, IDs, seeding, sweeps, registry, config loading."""

from __future__ import annotations

import math

import numpy as np
import pytest
from pydantic import ValidationError

from farel.config import FrozenConfig, expand_sweep, load_config
from farel.data.specs import EvalSubsetConfig, SplitConfig, SyntheticDatasetSpec
from farel.hashing import canonical_json, content_hash
from farel.ids import make_id, slugify
from farel.registry import Registry
from farel.seeding import derive_seed, make_rng

# --------------------------------------------------------------------------- hashing


def test_hash_independent_of_key_order():
    a = {"x": 1, "y": {"b": 2.5, "a": [1, 2]}}
    b = {"y": {"a": [1, 2], "b": 2.5}, "x": 1}
    assert content_hash(a) == content_hash(b)
    assert canonical_json(a) == canonical_json(b)


def test_hash_distinguishes_values_and_types():
    assert content_hash({"x": 1}) != content_hash({"x": 2})
    assert content_hash({"x": 1}) != content_hash({"x": 1.0})
    assert content_hash({"x": [1, 2]}) != content_hash({"x": [2, 1]})


def test_hash_rejects_non_finite():
    with pytest.raises(ValueError):
        content_hash({"x": math.nan})
    with pytest.raises(ValueError):
        content_hash({"x": math.inf})


def test_pydantic_model_hash_equals_dict_hash():
    cfg = SplitConfig(seed=3)
    assert cfg.config_hash() == content_hash(cfg.model_dump(mode="json"))


def test_numpy_scalars_are_normalised():
    assert content_hash({"x": np.int64(3), "y": np.float32(0.5)}) == content_hash(
        {"x": 3, "y": 0.5}
    )


def test_known_hash_is_stable():
    # Guards against accidental changes of the canonical serialisation, which
    # would silently change every artifact ID.
    assert canonical_json({"b": [1, 2.5, None, True], "a": "s"}) == (
        '{"a":"s","b":[1,2.5,null,true]}'
    )
    assert content_hash({"a": 1}) == "015abd7f5cc5"


# --------------------------------------------------------------------------- ids


def test_make_id_depends_on_config_and_parents():
    base = make_id("split", {"seed": 0}, ["ds-1"])
    assert base.startswith("split-")
    assert make_id("split", {"seed": 0}, ["ds-1"]) == base
    assert make_id("split", {"seed": 1}, ["ds-1"]) != base
    assert make_id("split", {"seed": 0}, ["ds-2"]) != base


def test_slugify():
    assert slugify("OpenML-CC18 Curated!") == "openml-cc18-curated"
    assert slugify("???") == "x"


# --------------------------------------------------------------------------- seeding


def test_derive_seed_deterministic_and_key_sensitive():
    assert derive_seed(0, "a", "b") == derive_seed(0, "a", "b")
    assert derive_seed(0, "a", "b") != derive_seed(0, "a", "c")
    assert derive_seed(0, "a") != derive_seed(1, "a")
    assert 0 <= derive_seed(5, "x") < 2**32


def test_make_rng_streams_reproducible():
    a = make_rng(1, "k").normal(size=5)
    b = make_rng(1, "k").normal(size=5)
    c = make_rng(1, "other").normal(size=5)
    np.testing.assert_array_equal(a, b)
    assert not np.allclose(a, c)


def test_negative_seed_rejected():
    with pytest.raises(ValueError):
        derive_seed(-1, "a")


# --------------------------------------------------------------------------- sweeps


def test_expand_sweep_cartesian_and_deterministic():
    base = {"model": {"width": 32}, "seed": 0}
    out = expand_sweep(base, {"seed": [0, 1], "model.width": [16, 64]})
    assert len(out) == 4
    assert out[0] == {"model": {"width": 16}, "seed": 0}
    assert base == {"model": {"width": 32}, "seed": 0}  # not mutated
    assert expand_sweep(base, {}) == [base]


def test_expand_sweep_rejects_bad_axes():
    with pytest.raises(TypeError):
        expand_sweep({}, {"a": "abc"})
    with pytest.raises(ValueError):
        expand_sweep({}, {"a": []})


# --------------------------------------------------------------------------- configs


def test_frozen_config_rejects_unknown_keys_and_mutation():
    with pytest.raises(ValidationError):
        EvalSubsetConfig(max_size=10, typo=1)
    cfg = EvalSubsetConfig()
    with pytest.raises(ValidationError):
        cfg.max_size = 3  # type: ignore[misc]


def test_split_fractions_must_sum_to_one():
    with pytest.raises(ValidationError):
        SplitConfig(train_frac=0.5, val_frac=0.2, test_frac=0.2)


def test_synthetic_spec_validation():
    with pytest.raises(ValidationError):
        SyntheticDatasetSpec(n_samples=10, n_features=3, n_informative=4)
    with pytest.raises(ValidationError):
        SyntheticDatasetSpec(n_samples=10, n_features=5, n_informative=2, n_interactions=2)


def test_load_config_from_yaml(tmp_path):
    path = tmp_path / "c.yaml"
    path.write_text("max_size: 100\nsampling_seed: 3\n")
    cfg = load_config(path, EvalSubsetConfig)
    assert cfg.max_size == 100 and cfg.sampling_seed == 3 and cfg.min_minority == 30


def test_frozen_config_hash_method():
    class C(FrozenConfig):
        a: int = 1

    assert C().config_hash() == content_hash({"a": 1})


# --------------------------------------------------------------------------- registry


def test_registry():
    reg: Registry[int] = Registry("thing")
    reg.register("one")(1)
    assert reg.get("one") == 1 and "one" in reg and reg.names() == ["one"]
    with pytest.raises(KeyError):
        reg.register("one")(2)
    with pytest.raises(KeyError, match="Registered"):
        reg.get("two")
