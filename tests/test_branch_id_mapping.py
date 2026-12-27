import numpy as np

from dopplerview.segmentation import process_masks
from dopplerview.cardiac import branches
from dopplerview.segmentation import pre_masks


def test_branch_signal_rows_follow_present_noncontiguous_ids():
    video = np.zeros((10, 2, 2), dtype=float)
    video[:, 0, 0] = 2
    video[:, 1, 1] = 5
    labeled_vessels = np.array([[2, 0], [0, 5]])

    signals = branches.get_filtered_branch_signals(
        video,
        labeled_vessels,
        sampling_frequency=40,
    )

    assert signals.shape == (2, 10)
    assert np.array_equal(signals[0], np.full(10, 2.0))
    assert np.array_equal(signals[1], np.full(10, 5.0))


def test_gradient_masks_map_signal_rows_to_actual_branch_ids(monkeypatch):
    labeled_vessels = np.array([[2, 2, 0], [0, 5, 5]])
    signals = np.ones((2, 20))
    monkeypatch.setattr(pre_masks, "compute_period", lambda *_args: 5)
    monkeypatch.setattr(
        pre_masks,
        "select_regular_peaks",
        lambda *_args: (np.array([1, 0]), []),
    )
    monkeypatch.setattr(pre_masks, "check_validity", lambda *_args: True)

    artery, vein = pre_masks.compute_pre_masks_by_systolic_gradient(
        signals,
        labeled_vessels,
        sampling_frequency=40,
    )

    assert np.array_equal(artery, labeled_vessels == 2)
    assert np.array_equal(vein, labeled_vessels == 5)


def test_clustering_masks_map_cluster_rows_to_actual_branch_ids(monkeypatch):
    class FakeKMeans:
        def __init__(self, **_kwargs):
            pass

        def fit_predict(self, _features):
            return np.array([0, 1])

    labeled_vessels = np.array([[2, 2, 0], [0, 5, 5]])
    signals = np.vstack([np.full(20, 2.0), np.full(20, 5.0)])
    monkeypatch.setattr(pre_masks, "KMeans", FakeKMeans)
    monkeypatch.setattr(
        pre_masks,
        "get_cycle_template",
        lambda branch, *_args, **_kwargs: (branch, 5),
    )
    monkeypatch.setattr(
        pre_masks,
        "compute_z",
        lambda template: complex(template[0], 0),
    )
    monkeypatch.setattr(
        pre_masks,
        "get_nb_of_positive_peaks",
        lambda signal, _period: 2 if signal[0] == 2 else 1,
    )

    artery, vein, labels, _ = pre_masks.compute_pre_masks_by_clustering(
        signals,
        labeled_vessels,
        sampling_frequency=40,
    )

    assert np.array_equal(artery, labeled_vessels == 2)
    assert np.array_equal(vein, labeled_vessels == 5)
    assert np.array_equal(labels, [0, 1])


