import numpy as np
import logging
from dopplerview.processing.signals import get_pulse_from_mask
from dopplerview.processing.temporal.filtering import get_filtered_pulse
from dopplerview.processing.temporal.outliers import detect_outliers_moving_median

logger = logging.getLogger(__name__)


def interpolate_outliers_signal(signal, mask):
    x = np.arange(len(signal))
    valid = ~mask
    
    if np.sum(valid) < 2:
        return signal.copy()
    
    return np.interp(x, x[valid], signal[valid])


def interpolate_outlier_frames(video, outlier_frames_mask):
    """
    Interpolate outlier frames in a 3D video array.

    Parameters:
        video (np.ndarray): 3D array of shape (T, H, W)
        outlier_frames_mask (np.ndarray): 1D boolean array of length T

    Returns:
        video_cleaned (np.ndarray): 3D array with interpolated outlier frames
    """
    video = np.asarray(video)
    outlier_frames_mask = np.asarray(outlier_frames_mask, dtype=bool)
    if video.ndim != 3:
        raise ValueError("video must have shape (T, H, W)")
    if outlier_frames_mask.ndim != 1 or outlier_frames_mask.size != video.shape[0]:
        raise ValueError(
            "outlier_frames_mask must be one-dimensional with one value per frame"
        )
    if outlier_frames_mask.all() and outlier_frames_mask.size:
        raise ValueError("at least one non-outlier frame is required for interpolation")

    if np.issubdtype(video.dtype, np.inexact):
        video_cleaned = video.copy()
    else:
        video_cleaned = video.astype(float)
    outlier_indices = np.where(outlier_frames_mask)[0]

    for idx in outlier_indices:
        # Find previous and next non-outlier frames
        prev_candidates = np.where(~outlier_frames_mask[:idx])[0]
        next_candidates = np.where(~outlier_frames_mask[idx+1:])[0] + idx + 1

        prev_frame = prev_candidates[-1] if len(prev_candidates) > 0 else None
        next_frame = next_candidates[0] if len(next_candidates) > 0 else None

        # Handle edge cases
        if prev_frame is None:
            prev_frame = next_frame
        if next_frame is None:
            next_frame = prev_frame

        if prev_frame == next_frame:
            video_cleaned[idx, :, :] = video[prev_frame, :, :]
        elif next_frame - prev_frame <= 2:  # If frames are close, just take the average
            alpha = (idx - prev_frame) / (next_frame - prev_frame)
            video_cleaned[idx, :, :] = (
                (1 - alpha) * video[prev_frame, :, :] +
                alpha * video[next_frame, :, :]
            )
        else:
            video_cleaned[idx, :, :] = np.nan

    return video_cleaned


def interpolate_outliers(video, signal, artery_mask, sampling_frequency):
    outlier_frames_mask = detect_outliers_moving_median(signal, window=5, threshold_factor=2)
    logger.info(f"    - Detected {outlier_frames_mask.sum()} outlier frames based on arterial pulse signal.")
    video = interpolate_outlier_frames(video, outlier_frames_mask)
    # video = remove_outliers(video, outlier_frames_mask)
    signal = get_pulse_from_mask(video, artery_mask)
    signal_filtered = get_filtered_pulse(signal, sampling_frequency=sampling_frequency)
    return video, signal_filtered
