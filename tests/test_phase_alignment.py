"""Regression cases for cardiac phases across M0 and every spectral channel."""

import h5py
import numpy as np
import pytest

from dopplerview.input_output.user_config import get_resource_path
from dopplerview.pipeline.dag import DAGEngine
from dopplerview.pipeline.steps.pulse_analysis import ComputeTemporalCuesStep, PulseAnalysisStep
from dopplerview.segmentation import pulse_analysis, signal_processing


CHANNELS = ("LF_M0_ff", "HF_M0_ff", "band_ratio_ff")


def _context(factory, video):
    mask = np.ones(video.shape[1:], dtype=bool)
    ctx = factory({
        "M0_ff_video": video,
        "pre_artery_mask": mask,
        "pre_vein_mask": mask,
        "choroidal_vessel_mask": mask,
        **{key: video for key in CHANNELS},
    })
    ctx.holodoppler_config = {"sampling_freq": 32768, "batch_stride": 512}
    ctx.output_manager.output = lambda *args, **kwargs: None
    return ctx


def test_identical_channels_share_phase_and_correlation_maps(
    fake_context_factory, bare_output_manager_factory, tmp_path
):
    # Exercise the actual filter, period estimate, frame selection and phase detector.
    pulse = 2 + np.sin(2 * np.pi * np.arange(640) / 64)
    video = pulse[:, None, None] * np.array([[1., 2.], [3., 4.]])
    ctx = _context(fake_context_factory, video)
    step = ComputeTemporalCuesStep()
    step.run(ctx)
    indices = ctx.require("retained_frame_indices")
    assert indices[0] > 0
    assert np.all(np.diff(indices) > 0)
    assert ctx.require("beat_selection_status") == "applied"
    for channel in CHANNELS:
        np.testing.assert_allclose(ctx.require(f"diasys_{channel}"), ctx.require("diasys_image"))
        np.testing.assert_allclose(ctx.require(f"correlation_{channel}"), ctx.require("correlation_M0"))

    manager = bare_output_manager_factory()
    manager.schema = manager.load_h5_schema(get_resource_path("h5_schema.json"))
    manager.h5_path = tmp_path / "output.h5"
    manager.output_enabled = False
    ctx.output_manager = manager
    manager.start()
    try:
        step.export(ctx)
    finally:
        manager.close_workers()
    with h5py.File(manager.h5_path) as h5:
        wave = h5["waveform/Retina"]
        assert wave["beat_selection_status"].asstr()[()] == "applied"
        np.testing.assert_array_equal(wave["retained_frame_indices"][()], indices)
        np.testing.assert_array_equal(
            wave["pre_arterial_pulse_cleaned"][()], wave["pre_arterial_pulse_filtered"][()][indices]
        )
        offsets = wave["systole_index_list"][()]
        assert np.all((0 <= offsets) & (offsets < len(indices)))


@pytest.mark.parametrize("peaks, scores, expected, status", [
    ([12, 32, 52, 72, 92], [1, 0, 1, 1], np.r_[2:32, 42:92], "applied"),
    ([12, 32, 52, 72, 92], [1, 1, 0, 0], np.arange(2, 52), "applied"),
    ([12, 32, 52, 72, 92], [0, 0, 0, 1], np.arange(100), "would_remove_over_half"),
    ([12, 32, 52, 72, 92], [0, 0, 0, 0], np.arange(100), "all_beats_rejected"),
    ([12], [], np.arange(100), "no_complete_beats"),
])
def test_phase_offsets_resolve_to_original_frames_after_internal_gap_or_fallback(
    monkeypatch, fake_context_factory, peaks, scores, expected, status
):
    t = np.arange(100, dtype=float)
    ctx = _context(fake_context_factory, (t ** 2)[:, None, None])
    for n, channel in enumerate(CHANNELS):
        ctx.set(channel, (np.sin(t * (n + 1)) + t ** 2 / 100)[:, None, None])
    scores = iter(scores)
    monkeypatch.setattr(pulse_analysis, "compute_period", lambda *args: 20)
    monkeypatch.setattr(pulse_analysis, "get_peaks", lambda *args, **kwargs: np.array(peaks))
    monkeypatch.setattr(pulse_analysis, "_safe_beat_correlation", lambda *args: next(scores))
    monkeypatch.setattr(
        pulse_analysis, "compute_diasys_image",
        lambda video, *_: (video[35] - video[10], [35], [10], video[35], video[10], [35]),
    )
    ComputeTemporalCuesStep().run(ctx)
    np.testing.assert_array_equal(ctx.require("retained_frame_indices"), expected)
    assert ctx.require("beat_selection_status") == status
    expected_pulse = ctx.require("pre_arterial_pulse_filtered")[expected]
    for channel in CHANNELS:
        selected = ctx.require(channel)[expected]
        np.testing.assert_allclose(ctx.require(f"diasys_{channel}"), selected[35] - selected[10])
        np.testing.assert_allclose(
            ctx.require(f"correlation_{channel}"),
            signal_processing.compute_correlation(selected, expected_pulse),
        )


def test_old_pulse_cache_is_invalidated(fake_context_factory):
    step = PulseAnalysisStep()
    ctx = fake_context_factory({k: 1 for k in step.produces}, config={"Mask": {}})
    ctx.holodoppler_config = {}
    old_step = PulseAnalysisStep()
    old_step.fingerprint_schema_version = 3
    ctx.metadata["step_hashes"][step.name] = old_step.fingerprint(ctx)
    assert DAGEngine([step])._should_run(step, ctx)


def test_late_upstroke_with_no_diastole_does_not_substitute_frame_zero():
    time = np.arange(100, dtype=float)
    pulse = np.tanh((time - 84) / 2)
    with pytest.raises(RuntimeError, match="no diastole frames"):
        pulse_analysis.compute_diasys_image(time[:, None, None], pulse, 64.0)


def test_empty_peak_selection_has_no_phase_map(monkeypatch):
    monkeypatch.setattr(pulse_analysis, "find_systole_index", lambda *_: ([], [], []))
    with pytest.raises(RuntimeError, match="without systole peaks"):
        pulse_analysis.compute_diasys_image(np.ones((10, 2, 2)), np.ones(10), 64.0)
