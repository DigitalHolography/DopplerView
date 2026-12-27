from types import SimpleNamespace

import numpy as np
import pytest

from dopplerview.pipeline.steps.choroidal_av_segmentation import ChoroidalAVSegmentationStep
from dopplerview.utils.shared_executor import SharedExecutor


def clustering_context():
    shape = (64, 96)
    vessels = np.zeros(shape, dtype=bool)
    for row in (10, 25, 40, 55):
        vessels[row, 10:85] = True
    phase = np.arange(240) * (2 * np.pi / 40)
    pulse = np.sin(phase) + .3 * np.sin(2 * phase)
    video = np.zeros((len(phase), *shape), dtype=np.float32)
    video[:, 10, :] = video[:, 25, :] = pulse[:, None]
    video[:, 40, :] = video[:, 55, :] = -pulse[:, None]
    high = video.copy()
    high[:, 40, :] = np.cos(phase)[:, None]
    data = dict(choroidal_vessel_mask=vessels, M0_ff_video=video,
                retinal_artery_mask=vessels & (np.indices(shape)[0] == 10),
                HF_M0_ff=high, LF_M0_ff=high.copy(), beat_period=40)
    return SimpleNamespace(require=data.__getitem__, get=data.get,
                           holodoppler_config={"sampling_freq": 80, "batch_stride": 1},
                           dopplerview_config={"Mask": {"ChoroidalSegmentationMethod": "clustering"}})


def test_two_stage_clustering_rectangular():
    ctx = clustering_context()
    step = ChoroidalAVSegmentationStep()
    artery, vein, aliased = step.get_masks(ctx)
    assert artery[10, 20] and artery[25, 20]
    assert vein[40, 20] and aliased[55, 20]
    assert np.max(artery.astype(int) + vein + aliased) == 1
    for mask in (artery, vein, aliased):
        assert mask.shape == (64, 96)
        assert not (mask & ~ctx.require("choroidal_vessel_mask")).any()


def test_no_aliases_and_config_switch(monkeypatch):
    ctx = clustering_context()
    step = ChoroidalAVSegmentationStep()
    for band in ("HF_M0_ff", "LF_M0_ff"):
        ctx.require(band)[:, 40, :] = ctx.require(band)[:, 10, :]
        ctx.require(band)[:, 55, :] = ctx.require(band)[:, 10, :]
    _, veins, aliased = step.get_masks(ctx)
    assert veins.any() and not aliased.any()
    config = step._relevant_config(ctx)
    ctx.dopplerview_config["Mask"]["ChoroidalSegmentationMethod"] = "threshold"
    assert step._relevant_config(ctx) != config
    monkeypatch.setattr(step, "get_masks_threshold", lambda ctx: "legacy")
    assert step.get_masks(ctx) == "legacy"


def test_clustering_rejects_missing_hf_and_unknown_method():
    ctx = clustering_context()
    ctx.require("HF_M0_ff")[:] = np.nan
    step = ChoroidalAVSegmentationStep()
    with pytest.raises(ValueError, match="usable HF"):
        step.get_masks(ctx)
    ctx.dopplerview_config["Mask"]["ChoroidalSegmentationMethod"] = "invalid"
    with pytest.raises(ValueError, match="Unknown"):
        step.get_masks(ctx)


@pytest.mark.parametrize("parallel", [False, True])
def test_no_aliased_candidates_preserves_other_masks(parallel):
    corr = np.zeros((512, 768))
    corr[20:40, 100:120] = .2
    corr[60:80, 200:220] = -.2
    values = {"correlation_M0": corr, "correlation_HF_M0_ff": np.zeros_like(corr)}
    executor = SharedExecutor(2, 2) if parallel else None
    try:
        ctx = SimpleNamespace(require=values.get, parallel=executor, dopplerview_config={"Mask": {}})
        artery, vein, aliased = ChoroidalAVSegmentationStep().get_masks(ctx)
        np.testing.assert_array_equal(artery, corr > 0)
        np.testing.assert_array_equal(vein, corr < 0)
        assert aliased.shape == corr.shape and not aliased.any()
    finally:
        if executor is not None:
            executor.shutdown()


@pytest.mark.parametrize("hf", [None, np.full((512, 768), np.nan)])
def test_unavailable_hf_is_not_a_negative_detection(hf):
    values = {"correlation_M0": np.zeros((512, 768)), "correlation_HF_M0_ff": hf}
    with pytest.raises(ValueError, match="no finite values"):
        ChoroidalAVSegmentationStep().get_masks(SimpleNamespace(require=values.get, dopplerview_config={"Mask": {}}))
