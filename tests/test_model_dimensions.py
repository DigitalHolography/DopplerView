from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from types import SimpleNamespace

import numpy as np
import pytest

from dopplerview.models.wrapper import BaseModelWrapper


class Model(BaseModelWrapper):
    def __init__(self, task, activation, forward):
        spec = SimpleNamespace(name="test", task=task, input_channels=["a"],
                               input_shape=[2, 4], output_shape=[2, 4],
                               input_norm="minmax", output_activation=activation)
        super().__init__(spec, "test")
        self.forward = forward

    def _forward(self, image):
        return self.forward(image)


def context(shape):
    return SimpleNamespace(require=lambda key: np.ones(shape, dtype=np.uint8))


def test_shared_model_restores_each_calls_shape():
    barrier = Barrier(2)

    def forward(image):
        assert image.shape == (1, 2, 4)
        barrier.wait(timeout=5)
        scores = np.full((1, 1, 2, 4), -10., dtype=np.float32)
        scores[0, 0, 0, 3] = 10
        return scores

    model = Model("retinal_vessel_segmentation", "sigmoid", forward)
    with ThreadPoolExecutor(2) as pool:
        shapes = [(512, 768), (768, 512)]
        for shape, result in zip(shapes, pool.map(model.predict_from_context, map(context, shapes))):
            assert result.shape == shape
            assert result[0, -1] > .99
            assert result[-1, 0] < .01


def test_resize_before_argmax_preserves_shared_class_and_singleton_axis():
    scores = np.zeros((1, 4, 1, 2), dtype=np.float32)
    scores[0, 1, 0, 0] = 1
    scores[0, 3, 0, 1] = 4
    model = Model("retinal_artery_vein_segmentation", "argmax", lambda x: scores)
    np.testing.assert_array_equal(model.predict_from_context(context((1, 3))), [[1, 3, 3]])


def test_square_prediction_matches_original_api():
    scores = np.arange(16, dtype=np.float32).reshape(1, 1, 4, 4)
    model = Model("retinal_vessel_segmentation", "sigmoid", lambda x: scores)
    model.spec.input_shape = [4, 4]
    ctx = context((4, 4))
    np.testing.assert_array_equal(model.predict_from_context(ctx), model.predict(model.prepare_input(ctx))[0, 0])


def test_misaligned_channels_rejected():
    model = Model("retinal_vessel_segmentation", "sigmoid", None)
    model.spec.input_channels = ["a", "b"]
    with pytest.raises(ValueError, match="aligned"):
        model.predict_from_context(SimpleNamespace(require={"a": np.ones((3, 4)), "b": np.ones((4, 3))}.get))


@pytest.mark.parametrize("task", ["optic_disc_detection", "optic_disc_segmentation"])
def test_single_box_scaled_once(task):
    model = Model(task, "none", lambda x: np.array([3, 1, 2, 1, .9])[:, None][None])
    np.testing.assert_allclose(model.predict_from_context(context((6, 8))), [[6, 3, 4, 3, .9]])


def test_classification_only_removes_batch():
    model = Model("eye_laterality_classification", "none", lambda x: np.array([[.2, .8]]))
    np.testing.assert_allclose(model.predict_from_context(context((512, 768))), [.2, .8])
