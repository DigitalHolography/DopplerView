from types import SimpleNamespace

import numpy as np
import pytest

from dopplerview.pipeline.steps.av_segmentation import ChoroidalAVSegmentationStep
from dopplerview.utils.shared_executor import SharedExecutor


@pytest.mark.parametrize("parallel", [False, True])
def test_no_aliased_candidates_preserves_other_masks(parallel):
    corr = np.zeros((512, 768))
    corr[20:40, 100:120] = .2
    corr[60:80, 200:220] = -.2
    values = {"correlation_M0": corr, "correlation_HF_M0_ff": np.zeros_like(corr)}
    executor = SharedExecutor(2, 2) if parallel else None
    try:
        ctx = SimpleNamespace(require=values.get, parallel=executor)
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
        ChoroidalAVSegmentationStep().get_masks(SimpleNamespace(require=values.get))
