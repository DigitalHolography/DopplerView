import numpy as np
from scipy.signal import butter
from scipy.signal import filtfilt
from dopplerview.processing.temporal import filtering


def get_filtered_branch_signals(video, labeled_vessels, sampling_frequency):
    """
    Get mean temporal signal for each branch in the labeled vessel mask.
    """
    video = np.asarray(video)
    labeled_vessels = np.asarray(labeled_vessels)
    if video.ndim != 3:
        raise ValueError("video must have shape (T, H, W)")
    if labeled_vessels.shape != video.shape[1:]:
        raise ValueError("labeled_vessels must match the video's spatial shape")
    if not np.isfinite(sampling_frequency) or sampling_frequency <= 30:
        raise ValueError("sampling_frequency must be greater than 30 Hz for a 15 Hz low-pass filter")

    num_frames = video.shape[0]
    branch_ids = np.unique(labeled_vessels)
    branch_ids = branch_ids[branch_ids > 0]
    signals = np.zeros((branch_ids.size, num_frames))
    b, a = butter(4, 15 / (sampling_frequency / 2), btype='low')
    padlen = 3 * max(len(a), len(b))
    moving_window = round(sampling_frequency * 0.1)

    flat_labels = labeled_vessels.ravel()
    vessel_positions = np.flatnonzero(flat_labels > 0)
    vessel_labels = flat_labels[vessel_positions]
    order = np.argsort(vessel_labels, kind="stable")
    vessel_positions = vessel_positions[order]
    vessel_labels = vessel_labels[order]
    vessel_pixels = video.reshape(num_frames, -1)[:, vessel_positions]

    for signal_index, branch_id in enumerate(branch_ids):
        start = np.searchsorted(vessel_labels, branch_id, side="left")
        stop = np.searchsorted(vessel_labels, branch_id, side="right")
        branch_pixels = vessel_pixels[:, start:stop]
        branch_mean = np.nanmean(branch_pixels, axis=1)

        if branch_mean.size <= padlen:
            signals[signal_index, :] = branch_mean
        else:
            signals[signal_index, :] = filtfilt(b, a, branch_mean)

        if moving_window > 1:
            signals[signal_index, :] = filtering.movmean(
                signals[signal_index, :], moving_window
            )

    return signals
