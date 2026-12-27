"""Resolve pulse timing from the same HD recording as the moment videos."""
import json

import h5py
import pytest

from dopplerview.input_output.read_folder import HolodopplerFolder
from dopplerview.pipeline.pipeline import Context
from dopplerview.pipeline.steps.pulse_analysis import ComputeTemporalCuesStep


TIMING = {"sampling_freq": 32000, "batch_stride": 512}


@pytest.fixture
def hd(tmp_path):
    root = tmp_path / "sample" / "sample_HD"
    (root / "h5").mkdir(parents=True)
    (root / "json").mkdir()
    with h5py.File(root / "h5/sample_HD_output.h5", "w") as handle:
        handle["moment0"] = [[[1.0]]]
    return root


def read_config(hd):
    folder = HolodopplerFolder(hd.parent)
    ctx = Context.__new__(Context)
    ctx.load_holodoppler_config(folder.holodoppler_config, input_file=folder.input_file)
    return ComputeTemporalCuesStep()._relevant_config(ctx)


def test_embedded_timing_beats_conflicting_sidecar_and_unrelated_h5(hd):
    with h5py.File(hd / "h5/other_output.h5", "w") as other:
        other["HD_parameters"] = json.dumps(dict(TIMING, batch_stride=1))
    with h5py.File(hd / "h5/sample_HD_output.h5", "a") as handle:
        handle["HD_parameters"] = json.dumps(TIMING)
    (hd / "json/sample_HD_parameters.json").write_text(json.dumps(dict(TIMING, batch_stride=2)))
    assert read_config(hd) == TIMING
    (hd / "json/sample_HD_parameters.json").unlink()
    (hd / "json").rmdir()
    assert read_config(hd) == TIMING


@pytest.mark.parametrize("filename", [
    "sample_HD_parameters.json", "parameters.json", "parameters_holodoppler.json",
])
def test_named_sidecar_supplies_both_timing_fields_for_legacy_inputs(hd, filename):
    # A header or footer may precede the HD settings in filesystem order.
    (hd / "json/sample_HV_header.json").write_text("{}")
    (hd / "json/sample_HV_footer.json").write_text("{}")
    with h5py.File(hd / "h5/sample_HD_output.h5", "a") as handle:
        handle["HD_parameters"] = json.dumps({"sampling_freq": 42})
    if filename == "sample_HD_parameters.json":
        (hd / "json/parameters.json").write_text(json.dumps(dict(TIMING, batch_stride=2)))
    (hd / "json" / filename).write_text(json.dumps(TIMING))
    assert read_config(hd) == TIMING


def test_wrong_or_incomplete_timing_is_not_silently_defaulted(hd):
    (hd / "json/sample_HV_header.json").write_text(json.dumps(TIMING))
    with pytest.raises(FileNotFoundError, match="timing"):
        read_config(hd)
    (hd / "json/parameters.json").write_text('{"batch_stride": 2}')
    with pytest.raises(ValueError, match="sampling_freq"):
        read_config(hd)


def test_legacy_h5_fallback_must_be_unambiguous(hd):
    (hd / "h5/sample_HD_output.h5").rename(hd / "h5/a_raw.h5")
    assert HolodopplerFolder(hd.parent).input_file.name == "a_raw.h5"
    (hd / "h5/b_raw.h5").touch()
    with pytest.raises(ValueError, match="Ambiguous"):
        HolodopplerFolder(hd.parent)
