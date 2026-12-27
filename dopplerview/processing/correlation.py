import numpy as np



def compute_correlation(video, signal):
    """
    Compute the zero-lag correlation between the video signal and the average signal in the mask.

    Parameters:
        video (np.ndarray): 3D array of shape (T, H, W)
        signal (np.ndarray): 1D temporal reference signal of length T

    Returns:
        R (np.ndarray): 2D correlation map of shape (H, W)
    """
    video = np.asarray(video)
    signal = np.asarray(signal)
    if video.ndim != 3:
        raise ValueError("video must have shape (T, H, W)")
    if signal.ndim != 1:
        raise ValueError("signal must be one-dimensional")
    if signal.size != video.shape[0]:
        raise ValueError("video and signal must have the same temporal length")
    if np.iscomplexobj(video) or np.iscomplexobj(signal):
        raise ValueError("video and signal must be real-valued")

    signal_valid = np.isfinite(signal)
    signal_work = signal.astype(float, copy=True)
    if signal_valid.any():
        signal_work[signal_valid] -= np.mean(signal_work[signal_valid])
    signal_work[~signal_valid] = 0

    work_dtype = video.dtype if np.issubdtype(video.dtype, np.floating) else float
    video_work = video.astype(work_dtype, copy=True)
    valid = np.isfinite(video_work) & signal_valid[:, np.newaxis, np.newaxis]
    video_work[~valid] = 0

    counts = np.sum(valid, axis=0, dtype=np.int64)
    safe_counts = np.maximum(counts, 1)
    video_means = np.sum(video_work, axis=0, dtype=float) / safe_counts
    signal_sums = np.einsum(
        "thw,t->hw",
        valid,
        signal_work,
        dtype=float,
        optimize=True,
    )
    signal_means = signal_sums / safe_counts

    # Reuse the video copy for centered pixel signals to keep peak memory near
    # one full video plus the finite-sample mask.
    np.subtract(video_work, video_means, out=video_work, casting="unsafe")
    video_work[~valid] = 0

    covariance = np.einsum(
        "thw,t->hw",
        video_work,
        signal_work,
        dtype=float,
        optimize=True,
    )
    video_sum_squares = np.einsum(
        "thw,thw->hw",
        video_work,
        video_work,
        dtype=float,
        optimize=True,
    )
    signal_sum_squares = np.einsum(
        "thw,t->hw",
        valid,
        signal_work ** 2,
        dtype=float,
        optimize=True,
    ) - counts * signal_means ** 2
    signal_sum_squares = np.maximum(signal_sum_squares, 0)
    denominator = np.sqrt(video_sum_squares * signal_sum_squares)

    correlation = np.full(video.shape[1:], np.nan, dtype=float)
    defined = (counts >= 2) & (denominator > np.finfo(float).eps)
    correlation[defined] = covariance[defined] / denominator[defined]
    correlation[defined] = np.clip(correlation[defined], -1, 1)
    return correlation
