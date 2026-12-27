import numpy as np
from scipy.signal import find_peaks
from scipy.signal import savgol_filter
from scipy.interpolate import CubicSpline
from scipy.interpolate import interp1d
from dopplerview.cardiac.templates import get_cycle_template
from dopplerview.cardiac.templates import get_cycle_templates


def get_beats(signal, sys_idx, target_len=None):
    """
    Parameters
    ----------
    signal : 1D array
    sys_idx : array-like
        Indices of systolic peaks (length = n_beats + 1 ideally)
    target_len : int or None
        Length to interpolate each beat to. If None, uses max beat length.

    Returns
    -------
    beats : (n_beats, target_len)
    """
    
    signal = np.asarray(signal)
    sys_idx = np.asarray(sys_idx, dtype=int).reshape(-1)
    if sys_idx.size < 2:
        empty_length = 0 if target_len is None else int(target_len)
        return np.empty((0, max(0, empty_length)), dtype=float)
    if np.any(np.diff(sys_idx) <= 0):
        raise ValueError("sys_idx must contain strictly increasing peak indices")
    if sys_idx[0] < 0 or sys_idx[-1] > signal.size:
        raise ValueError("peak indices must lie within the signal")
    n_beats = len(sys_idx) - 1

    # --- Determine target length ---
    lengths = np.diff(sys_idx)
    if target_len is None:
        target_len = int(np.max(lengths))
    target_len = int(target_len)
    if target_len < 1:
        raise ValueError("target_len must be positive")

    beats = np.zeros((n_beats, target_len))

    # --- Process each beat ---
    for i in range(n_beats):
        start, end = sys_idx[i], sys_idx[i + 1]
        beat = signal[start:end]

        if len(beat) < 2:
            beats[i, :] = np.nan
            continue

        # Normalize time axis
        x_old = np.linspace(0, 1, len(beat))
        x_new = np.linspace(0, 1, target_len)

        f = interp1d(x_old, beat, kind='linear', fill_value="extrapolate")
        beats[i, :] = f(x_new)

    # --- Median beat (robust template) ---
    return beats


def fill_with_beat(beat, start_offset, end_offset, length):
    """
    Fill the start and end of the signal with the average beat to create a pseudo beat.
    """
    beat = np.asarray(beat)
    l = len(beat)
    if l == 0:
        raise ValueError("beat must not be empty")
    pseudo_signal = np.zeros(length)
    i = start_offset

    # If the beat is shorter than the offsets, we need to repeat it
    for i in range(start_offset // l):
        index = i * l + start_offset % l
        pseudo_signal[index:index + l] = beat
    for i in range(end_offset // l):
        index = length - end_offset + i * l
        pseudo_signal[index:index + l] = beat

    # Fill the remaining part with the appropriate segment of the beat
    start_remainder = start_offset % l
    if start_remainder > 0:
        pseudo_signal[:start_remainder] = beat[-start_remainder:]
    if end_offset % l > 0:
        pseudo_signal[-(end_offset % l):] = beat[:(end_offset % l)]
    return pseudo_signal


def get_pseudo_signal(beat, peaks, length):
    """
    Create a pseudo beat by repeating the average beat and aligning it with the peaks.
    """
    beat = np.asarray(beat)
    if beat.size == 0:
        raise ValueError("beat must not be empty")
    x_old = np.linspace(0, 1, len(beat))
    if peaks is None or len(peaks) == 0:
        pseudo_signal = np.tile(beat, (length // len(beat) + 1))[:length]
        return pseudo_signal

    pseudo_signal = fill_with_beat(beat, int(peaks[0]), length - int(peaks[-1]), length)
    f = interp1d(x_old, beat, kind='linear', fill_value="extrapolate")
    for i in range(len(peaks) - 1):
        pseudo_signal[peaks[i]:peaks[i + 1]] = f(np.linspace(0, 1, peaks[i + 1] - peaks[i]))
        
    return pseudo_signal


def correct_signal(signal, pseudo_signal, k=2):
    """
    Correct the signal using a robust method based on the pseudo signal.
    
    Parameters
    ----------
    signal : 1D array
        The original signal to be corrected.
    pseudo_signal : 1D array
        The pseudo signal used as a reference.
    k : float
        Tuning parameter for the soft rejection (default: 1.5).
    
    Returns
    -------
    signal_clean : 1D array
        The corrected signal.
    """

    signal = np.asarray(signal)
    pseudo_signal = np.asarray(pseudo_signal)
    if signal.shape != pseudo_signal.shape:
        raise ValueError("signal and pseudo_signal must have the same shape")
    if k <= 0:
        raise ValueError("k must be positive")

    residual = signal - pseudo_signal

    # robust scale
    sigma = 1.4826 * np.median(np.abs(residual))

    # weight (soft rejection)
    if not np.isfinite(sigma) or sigma <= np.finfo(float).eps:
        return signal.copy()
    alpha = np.clip(1 - (np.abs(residual) / (k * sigma)), 0, 1)

    signal_clean = pseudo_signal + alpha * residual
    return signal_clean


def get_peaks(signal, beat_period, height_percentile=80, distance_tolerance=0.8):
    """
    Get peaks of the signal using a robust method based on the beat period.
    """
    signal = np.asarray(signal).reshape(-1)
    if beat_period is None or not np.isfinite(beat_period) or beat_period <= 0:
        raise ValueError("beat_period must be a finite positive number")
    if signal.size < 3:
        return np.empty(0, dtype=int)
    diff_artery_signal = np.gradient(signal)
    min_peak_height = np.percentile(diff_artery_signal, height_percentile)
    min_peak_distance = max(1, int(beat_period * distance_tolerance))  # Allow some variability in heart rate

    peaks, _ = find_peaks(
        diff_artery_signal,
        height=min_peak_height,
        distance=min_peak_distance
    )

    return peaks


def correct_signal_with_heartbeat(signal, beat_period, sampling_freq=None, k=2, distance_tolerance=0.8, use_peaks=True):
    """Correct the signal using heartbeat-based correction.
    Parameters
    ----------
    signal : 1D array
        The original signal to be corrected.
    beat_period : int
        The estimated period of the heartbeat in samples.
    k : float
        Tuning parameter for the soft rejection (default: 2).
    distance_tolerance : float
        Tolerance for peak distance (default: 0.8).
    use_peaks : bool
        Whether to use peaks for correction (default: True).

    Returns
    -------
    corrected_signal : 1D array
        The corrected signal.
    """
    signal = np.asarray(signal)
    signal_length = len(signal)
    if use_peaks:
        peaks = get_peaks(signal, beat_period, distance_tolerance=distance_tolerance)
        if peaks.size < 2:
            return signal.copy()
        beats = get_beats(signal, peaks, target_len=signal_length)
        average_beat = np.nanmedian(beats, axis=0)
    else:
        peaks = None
        average_beat, beat_period = get_cycle_template(signal, sampling_freq=sampling_freq, beat_period=beat_period, return_period=True)

    pseudo_signal = get_pseudo_signal(average_beat, peaks=peaks, length=signal_length)
    corrected_signal = correct_signal(signal, pseudo_signal, k=k)
    return corrected_signal


def _safe_beat_correlation(beat, reference):
    """Return zero when a beat pair cannot define a Pearson correlation."""
    beat = np.asarray(beat, dtype=float)
    reference = np.asarray(reference, dtype=float)
    valid = np.isfinite(beat) & np.isfinite(reference)
    if np.count_nonzero(valid) < 2:
        return 0.0
    beat_centered = beat[valid] - np.mean(beat[valid])
    reference_centered = reference[valid] - np.mean(reference[valid])
    denominator = np.linalg.norm(beat_centered) * np.linalg.norm(reference_centered)
    if denominator <= np.finfo(float).eps:
        return 0.0
    return float(np.dot(beat_centered, reference_centered) / denominator)


def remove_bad_beats(signal, beat_period, threshold=0.5):
    """Remove bad beats from the signal based on correlation with the average beat."""
    signal = np.asarray(signal)
    peaks = get_peaks(signal, beat_period)
    if peaks.size < 2:
        return signal.copy(), signal.copy(), np.empty(0, dtype=float)
    beats = get_beats(signal, peaks)
    median_beat = np.nanmedian(beats, axis=0)

    # Compute correlation of each beat with the average beat
    correlations = np.array([
        _safe_beat_correlation(beat, median_beat) for beat in beats
    ])
    good_beats_mask = correlations > threshold
    if not np.any(good_beats_mask):
        return signal.copy(), signal.copy(), correlations

    # Create a cleaned signal by keeping only good beats
    beat_signal = get_pseudo_signal(median_beat, peaks, len(signal))
    keep_samples = np.zeros(signal.shape, dtype=bool)
    for i, is_good in enumerate(good_beats_mask):
        if is_good:
            start, end = peaks[i], peaks[i + 1]
            keep_samples[start:end] = True
        else:
            start, end = peaks[i], peaks[i + 1]
            beat_signal[start:end] = 0

    return signal[keep_samples], beat_signal[keep_samples], correlations


def remove_bad_beats_on_video(signal, video, beat_period, threshold=0.5, distance_tolerance=0.8, use_peaks=True):
    """Remove frames on the video corresponding to bad beats from the signal based on correlation with the average beat."""
    signal = np.asarray(signal)
    video = np.asarray(video)
    if video.shape[0] != signal.size:
        raise ValueError("video and signal must have the same temporal length")
    if use_peaks:
        signal_length = len(signal)
        peaks = get_peaks(signal, beat_period, distance_tolerance=distance_tolerance)
        if peaks.size < 2:
            return (
                signal.copy(),
                video.copy(),
                signal.copy(),
                np.empty(0, dtype=float),
                peaks,
            )
        beats = get_beats(signal, peaks, target_len=signal_length)
        median_beat = np.nanmedian(beats, axis=0)
    else:
        beats = get_cycle_templates(signal, beat_period)
        if beats.shape[0] == 0:
            return (
                signal.copy(),
                video.copy(),
                signal.copy(),
                np.empty(0, dtype=float),
                np.empty(0, dtype=int),
            )
        peaks = np.arange(beats.shape[0] + 1, dtype=int) * int(beat_period)
        median_beat = np.nanmedian(beats, axis=0)

    # Compute correlation of each beat with the average beat
    correlations = np.array([
        _safe_beat_correlation(beat, median_beat) for beat in beats
    ])
    good_beats_mask = correlations > threshold
    if not np.any(good_beats_mask):
        return signal.copy(), video.copy(), signal.copy(), median_beat, peaks

    # Create a cleaned signal by keeping only good beats
    beat_signal = get_pseudo_signal(median_beat, peaks, len(signal))
    mask_signal = np.zeros(signal.shape, dtype=bool)
    for i, is_good in enumerate(good_beats_mask):
        if is_good:
            start, end = max(peaks[i]-10,0), peaks[i + 1] # keep the beat and a small window before the peak to capture the systolic upstroke

            mask_signal[start:end] = True

    cleaned_video = video[mask_signal]
    cleaned_signal = signal[mask_signal]

    return cleaned_signal, cleaned_video, beat_signal, median_beat, peaks


# Backward compatibility for notebooks that used the accidental duplicated
# suffix before the public function name was corrected.
remove_bad_beats_on_video_on_video = remove_bad_beats_on_video


def select_regular_peaks(signals_n, method, idx0, threshold=0.1, tolerance=0.3):
    gradient_n = np.gradient(signals_n, axis=1)

    if method == "minmax":
        return _select_minmax(signals_n, gradient_n, idx0)

    raise NotImplementedError


def _select_minmax(signals_n, gradient_n, idx0):
    """
    Python equivalent of MATLAB select_minmax
    """

    num_branches = signals_n.shape[0]

    s_idx = np.zeros(num_branches, dtype=int)
    locs_n = []

    for i in range(num_branches):
        # --- find peaks in |gradient| ---
        peaks, properties = find_peaks(
            np.abs(gradient_n[i]),
            distance=int(0.8 * idx0),
            prominence=1e-6   # helps avoid spurious peaks
        )

        locs = peaks

        # values of gradient at peak positions
        peaks_v = gradient_n[i, locs]

        # count positive peaks
        c = np.sum(peaks_v > 0)

        if c > len(locs) / 2:
            s_idx[i] = 1
        else:
            s_idx[i] = 0

        locs_n.append(locs)

    return s_idx, locs_n

# def compute_idx0(signals_n, sampling_frequency,
#                  fmin=0.5, fmax=2.0):
#     """
#     Robust estimation of cardiac period (idx0)
#     """

#     num_frames = signals_n.shape[1]

#     # --- Robust average ---
#     avg_signal = np.median(signals_n, axis=0)

#     # --- Detrend ---
#     avg_signal = detrend(avg_signal, type='linear')

#     # --- Windowing ---
#     window = np.hanning(num_frames)
#     avg_signal = avg_signal * window

#     # --- FFT ---
#     Y = np.fft.rfft(avg_signal)
#     P = np.abs(Y)**2

#     # --- Frequency vector ---
#     f = np.fft.rfftfreq(num_frames, d=1/sampling_frequency)

#     # --- Physiological band ---
#     mask = (f > fmin) & (f < fmax)
#     f_sel = f[mask]
#     P_sel = P[mask]

#     if len(P_sel) == 0 or np.sum(P_sel) == 0:
#         return None

#     # --- Smooth spectrum ---
#     P_sel = gaussian_filter1d(P_sel, sigma=2)

#     # --- Weighted frequency (robust) ---
#     f0 = np.sum(f_sel * P_sel) / np.sum(P_sel)

#     # --- Convert to index ---
#     t0 = 1 / f0
#     idx0 = int(round(t0 * sampling_frequency))

#     return idx0


def get_nb_of_positive_peaks(signal, beat_period):
    gradient = np.gradient(signal)
    # --- find peaks in |gradient| ---
    peaks, properties = find_peaks(
        np.abs(gradient),
        distance=int(0.8 * beat_period),
        prominence=1e-6   # helps avoid spurious peaks
    )

    # values of gradient at peak positions
    peaks_v = gradient[peaks]

    # count positive peaks
    return np.sum(peaks_v > 0)


def clean_cardiac_signal(sig, fs=250):
    sig = sig.copy().astype(float)

    # Step 1: Detect sudden large jumps (lead-off, disconnection)
    diff = np.abs(np.diff(sig))
    threshold = 3 * np.std(diff)
    bad_idx = np.where(diff > threshold)[0] + 1  # indices after the jump

    # Expand bad regions by a small window around each jump
    mask = np.zeros(len(sig), dtype=bool)
    for i in bad_idx:
        mask[max(0, i-3):min(len(sig), i+10)] = True

    # Step 2: Hampel identifier for isolated spikes
    window = 11
    for i in range(window//2, len(sig) - window//2):
        if mask[i]:
            continue
        local = sig[i - window//2 : i + window//2 + 1]
        med = np.median(local)
        mad = np.median(np.abs(local - med))
        if np.abs(sig[i] - med) > 3 * 1.4826 * mad:
            mask[i] = True

    # Step 3: Cubic spline interpolation over bad regions
    good = ~mask
    x_good = np.where(good)[0]
    cs = CubicSpline(x_good, sig[good])
    sig[mask] = cs(np.where(mask)[0])

    # Step 4: Savitzky-Golay smoothing (preserves peaks)
    sig = savgol_filter(sig, window_length=9, polyorder=3)

    return sig, mask

# ================================ Diastole/Systole Analysis ================================ #


def validate_peaks(sys_idx_list, min_distance):
    """
    Validate Peaks (Removes peaks that are too close)
    Equivalent to MATLAB validate_peaks.
    """

    sys_idx_list = list(sys_idx_list)
    i = 0

    while i < len(sys_idx_list) - 1:
        if sys_idx_list[i + 1] - sys_idx_list[i] < min_distance:
            # remove next peak
            sys_idx_list.pop(i + 1)
        else:
            i += 1

    return sys_idx_list


def find_systole_index(
    pulse_artery,
    sampling_freq,
    pulse_vein=None,
    thresh=95,
):
    """
    FIND_SYSTOLE_INDEX Identifies systole peaks in the pulse signal.

    Inputs:
        pulse_artery : 1D numpy array
        pulse_vein    : optional 1D numpy array
        savepng      : bool
        lowpass_freq : float

    Outputs:
        sys_idx_list
        sys_max_list
        sys_min_list
    """

    dt = 1.0 / sampling_freq

    flagVein = pulse_vein is not None and len(pulse_vein) > 0

    # ---------------- Step 1: Compute derivative ----------------
    diff_artery_signal = np.gradient(pulse_artery)

    if flagVein:
        diff_vein_signal = np.gradient(pulse_vein)

    # ---------------- Step 2: Detect peaks ----------------
    min_duration = 0.5  # seconds
    min_peak_height = np.percentile(diff_artery_signal, thresh)
    min_peak_distance = int(np.floor(min_duration / dt))

    peaks, _ = find_peaks(
        diff_artery_signal,
        height=min_peak_height,
        distance=min_peak_distance
    )

    sys_idx_list = peaks.tolist()

    # ---------------- Step 3: Validate peaks ----------------
    sys_idx_list = validate_peaks(sys_idx_list, 10)

    # ---------------- Step 4: Find local maxima and minima ----------------
    num_peaks = len(sys_idx_list)

    if num_peaks == 0:
        raise RuntimeError(
            "No systole peaks detected. Check signal quality or adjust parameters."
        )

    sys_max_list = np.zeros(num_peaks, dtype=int)
    sys_min_list = np.zeros(num_peaks, dtype=int)

    # main cycles
    for i in range(num_peaks - 1):
        L = sys_idx_list[i + 1] - sys_idx_list[i]
        D = int(round(L / 2))

        # --- max in first half ---
        start = sys_idx_list[i]
        end = start + D + 1
        local = pulse_artery[start:end]
        amax = np.argmax(local)
        sys_max_list[i] = start + amax

        # --- min in second half ---
        start2 = sys_idx_list[i] + D
        end2 = sys_idx_list[i + 1]
        local2 = pulse_artery[start2:end2]
        amin = np.argmin(local2)
        sys_min_list[i + 1] = start2 + amin

    # --- minimum before first cycle ---
    first_peak = sys_idx_list[0]
    amin = np.argmin(pulse_artery[:first_peak + 1])
    sys_min_list[0] = amin

    # --- maximum after last cycle ---
    last_peak = sys_idx_list[-1]
    amax = np.argmax(pulse_artery[last_peak:])
    sys_max_list[-1] = last_peak + amax

    # MATLAB transposes → ensure row-like arrays
    sys_max_list = sys_max_list.tolist()
    sys_min_list = sys_min_list.tolist()

    return (
        sys_idx_list,
        sys_max_list,
        sys_min_list,
    )
