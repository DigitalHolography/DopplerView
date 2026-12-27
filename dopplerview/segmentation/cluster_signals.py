"""Two-stage choroidal branch classification from ChoroidSegmentation."""

import numpy as np
from sklearn.cluster import KMeans

from dopplerview.segmentation import process_masks
from dopplerview.cardiac import beats
from dopplerview.cardiac import branches
from dopplerview.cardiac.templates import get_cycle_template
from dopplerview.processing.temporal import filtering
from dopplerview.processing import signals as signal_extraction
from dopplerview.processing import correlation


def fourier_features_embedding(signals, period):
    if period is None or not np.isfinite(period) or period < 7:
        raise ValueError("Three harmonics require at least seven frames per beat")
    templates = np.array([get_cycle_template(s, beat_period=period)
                          for s in signals], dtype=float)
    centered = templates - templates.mean(axis=1, keepdims=True)
    spectrum = np.fft.rfft(centered, axis=1)[:, 1:4]
    amplitude = np.abs(spectrum[:, 0])
    tolerance = np.finfo(float).eps * np.maximum(1, np.linalg.norm(centered, axis=1))
    if not np.isfinite(spectrum).all() or np.any(amplitude <= tolerance):
        raise ValueError("Choroidal branch has no usable first harmonic")
    normalized = spectrum / amplitude[:, None]
    return np.stack((normalized.real, normalized.imag), axis=-1).reshape(len(signals), 6)



def split_arteries(video, labels, frequency, period):
    ids = np.unique(labels[labels > 0])
    if ids.size < 2:
        raise ValueError("Choroidal clustering requires at least two vessel branches")
    signals = branches.get_filtered_branch_signals(video, labels, frequency)
    features = fourier_features_embedding(signals, period)
    model = KMeans(n_clusters=2, n_init=20, random_state=0).fit(features)
    if np.unique(model.labels_).size != 2:
        raise ValueError("Cannot separate choroidal branches into two distinct clusters")

    # K-means IDs are arbitrary. Compare pulse peaks, then systolic upstroke.
    masks = []
    scores = []
    for cluster in sorted(range(2), key=lambda i: tuple(model.cluster_centers_[i])):
        mask = np.isin(labels, ids[model.labels_ == cluster])
        pulse = signal_extraction.get_pulse_from_mask(video, mask)
        filtered = filtering.get_filtered_pulse(pulse, frequency)
        peaks = beats.get_nb_of_positive_peaks(filtered, period)
        masks.append(mask)
        scores.append((peaks, np.max(np.gradient(filtered))))
    if scores[0] == scores[1]:
        raise ValueError("Ambiguous choroidal artery and vein pulses")
    return masks if scores[0] > scores[1] else masks[::-1]


def split_veins(candidates, retinal, high, low):
    labels, _ = process_masks.get_labeled_vessels(candidates, mask_optic_disc=True)
    ids = np.unique(labels[labels > 0])
    if not ids.size:
        raise ValueError("No choroidal branches available for alias classification")
    reference = signal_extraction.get_pulse_from_mask(high, retinal.astype(bool))
    bands = []
    for video in (high, low):
        corr = correlation.compute_correlation(video, reference)
        bands.append([np.nanmean(corr[labels == i]) for i in ids])

    # The research thresholds operate on the joint range of both bands.
    values = np.column_stack(bands)
    if not np.isfinite(values).all():
        raise ValueError("Unusable choroidal branch correlations")
    span = np.ptp(values)
    if span <= np.finfo(float).eps:
        # A constant stack maps to the midpoint of [-1, 1].
        return np.zeros_like(candidates, dtype=bool), labels > 0
    normalized = 2 * (values - values.min()) / span - 1
    negative = np.all(normalized < [0, -0.05], axis=1)
    if negative.any() and not negative.all():
        # The lower median correlation identifies the aliased group.
        negative_score = np.median(normalized[negative], axis=0).mean()
        other_score = np.median(normalized[~negative], axis=0).mean()
        if negative_score > other_score:
            negative = ~negative
    return np.isin(labels, ids[negative]), np.isin(labels, ids[~negative])
