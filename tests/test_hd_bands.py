"""Exercise the HD reader with real HDF5 datasets and deliberate decoys."""

import json

import h5py
import numpy as np
import pytest

from dopplerview.pipeline.dag import DAGEngine
from dopplerview.pipeline.steps.read_moments import ReadMomentsStep


LOW = "band_7_3000.0_6000.5"
MID = "band_0_6000.5_9000"
HIGH = "band_1_9e+03_1.8E4"
SHAPE = (5, 1, 3)


@pytest.fixture
def hd(tmp_path):
    path = tmp_path / "input.h5"
    with h5py.File(path, "w") as h5:
        for i in range(3):
            h5[f"moment{i}"] = np.full(SHAPE, i)
        h5["band_2_1_2_time_projection"] = np.zeros(SHAPE[1:])
        h5["band_ratio"] = np.zeros(SHAPE)
        h5["not_a_band"] = np.zeros(SHAPE)
        h5.create_group("band_1_111_222")
    return path


@pytest.mark.parametrize("names", [
    ["LF_M0", "HF_M0"],
    ["band_3000_6000", "band_9000_18000"],
    ["band_7_3000_6000", "band_0_10000_18000"],
    [LOW, MID, HIGH],
])
def test_legacy_extrema_ignore_index_projections_and_groups(hd, names):
    with h5py.File(hd, "a") as h5:
        for index, name in reversed(list(enumerate(names))):
            h5[name] = np.full(SHAPE, index + 10)
    outputs = ReadMomentsStep().read_hdf5(hd)
    assert all(value.shape == SHAPE for value in outputs)
    np.testing.assert_array_equal(outputs[-2], 10)
    np.testing.assert_array_equal(outputs[-1], 9 + len(names))


def test_explicit_roles_disambiguate_duplicate_ranges_and_override_aliases(hd):
    with h5py.File(hd, "a") as h5:
        h5["HD_parameters"] = json.dumps({"band_roles": {"low": LOW, "high": HIGH}})
        for index, name in enumerate(["LF_M0", "HF_M0", "band_8_3000_6000.5", LOW, MID, HIGH]):
            h5[name] = np.full(SHAPE, index)
    *_, low, high = ReadMomentsStep().read_hdf5(hd)
    np.testing.assert_array_equal(low, 3)
    np.testing.assert_array_equal(high, 5)


@pytest.mark.parametrize("has_roles", [True, False])
def test_incomplete_pair_preserves_moments_without_inventing_a_band(
    hd, fake_context_factory, has_roles
):
    with h5py.File(hd, "a") as h5:
        if has_roles:
            h5["HD_parameters"] = json.dumps({"band_roles": {"low": LOW, "high": HIGH}})
            h5[MID] = np.ones(SHAPE)
        h5[LOW] = np.ones(SHAPE)
    ctx = fake_context_factory({"input_file": hd})
    ctx.output_manager.output = lambda *args: None
    step = ReadMomentsStep()
    step.run(ctx)
    assert all(ctx.has(k) for k in step.produces)
    assert ctx.require("LF_M0") is None and ctx.require("HF_M0") is None
    np.testing.assert_array_equal(ctx.require("moment2"), 2)


@pytest.mark.parametrize("roles", [
    None, {"low": LOW}, {"low": HIGH, "high": LOW}, {"low": LOW, "high": LOW},
    {"low": "band_ratio", "high": HIGH}, {"low": "band_0_30_10", "high": HIGH},
])
def test_invalid_roles_cannot_fall_back_to_other_datasets(hd, roles):
    with h5py.File(hd, "a") as h5:
        h5["HD_parameters"] = json.dumps({"band_roles": roles})
        h5[LOW] = h5[HIGH] = np.ones(SHAPE)
    with pytest.raises(ValueError, match="band_roles|frequency"):
        ReadMomentsStep().read_hdf5(hd)


def test_ambiguous_legacy_extrema_are_rejected(hd):
    with h5py.File(hd, "a") as h5:
        h5[LOW] = h5["band_6_3000_6000.5"] = h5[HIGH] = np.ones(SHAPE)
    with pytest.raises(ValueError, match="Ambiguous"):
        ReadMomentsStep().read_hdf5(hd)


@pytest.mark.parametrize("shape", [(5, 3), (6, 1, 3), (5, 1, 4), (0, 1, 3)])
def test_misaligned_or_nonvideo_bands_are_rejected(hd, shape):
    with h5py.File(hd, "a") as h5:
        h5[LOW] = np.ones(SHAPE)
        h5[HIGH] = np.ones(shape)
    with pytest.raises(ValueError, match="shape|3-D"):
        ReadMomentsStep().read_hdf5(hd)


def test_consistent_bands_must_also_match_moments(hd):
    with h5py.File(hd, "a") as h5:
        h5[LOW] = h5[HIGH] = np.ones((3, 5, 1))
    with pytest.raises(ValueError, match="shape"):
        ReadMomentsStep().read_hdf5(hd)


def test_old_band_cache_is_invalidated(hd, fake_context_factory):
    step = ReadMomentsStep()
    ctx = fake_context_factory({"input_file": hd, **{k: 1 for k in step.produces}})
    old_step = ReadMomentsStep()
    old_step.fingerprint_schema_version = 2
    ctx.metadata["step_hashes"][step.name] = old_step.fingerprint(ctx)
    assert DAGEngine([step])._should_run(step, ctx)


@pytest.mark.parametrize("names", [
    ("LF_M0", "HF_M0", LOW, HIGH),
    (LOW, HIGH, "band_0_999", "band_30000_40000"),
])
def test_legacy_pair_naming_schemes_are_never_mixed(hd, names):
    with h5py.File(hd, "a") as h5:
        for index, name in enumerate(names):
            h5[name] = np.full(SHAPE, index)
    *_, low, high = ReadMomentsStep().read_hdf5(hd)
    np.testing.assert_array_equal(low, 0)
    np.testing.assert_array_equal(high, 1)
