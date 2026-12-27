import numpy as np
from scipy.signal import butter, filtfilt, savgol_filter


def movmean(x, k):
    x = np.asarray(x, dtype=float)
    n = len(x)
    y = np.empty(n)

    half = k // 2

    for i in range(n):
        start = max(0, i - half)
        end = min(n, i + half + 1)
        y[i] = np.mean(x[start:end])

    return y


def post_smooth(signal, window=21, poly=3):
    return savgol_filter(signal, window, poly)  

# Detect outliers using a moving median and threshold


def get_filtered_pulse(pulse, sampling_frequency, cutoff=15, order=4):
    """
    Apply a low-pass Butterworth filter to the pulse signal.
    Parameters:
    pulse (np.ndarray): 1D array representing the pulse signal
    sampling_frequency (float): Sampling frequency of the pulse signal
    Returns:
    filtered_pulse (np.ndarray): 1D array representing the filtered pulse signal
    """
    pulse = np.asarray(pulse)
    if pulse.ndim != 1:
        raise ValueError("pulse must be one-dimensional")
    if not np.isfinite(sampling_frequency) or sampling_frequency <= 0:
        raise ValueError("sampling_frequency must be finite and positive")
    if not np.isfinite(cutoff) or cutoff <= 0 or cutoff >= sampling_frequency / 2:
        raise ValueError("cutoff must lie strictly between 0 and the Nyquist frequency")
    if not isinstance(order, (int, np.integer)) or order < 1:
        raise ValueError("order must be a positive integer")

    b, a = butter(order, cutoff / (sampling_frequency / 2), btype="low")
    padlen = 3 * max(len(a), len(b))
    if pulse.size <= padlen:
        return pulse.copy()
    filtered_pulse = filtfilt(b, a, pulse)
    return filtered_pulse
