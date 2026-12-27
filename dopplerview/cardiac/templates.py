import numpy as np
from scipy.signal import detrend
from scipy.ndimage import gaussian_filter1d


def compute_period(signal, sampling_frequency,
                 fmin=0.5, fmax=2.0):
    """
    Robust estimation of cardiac period in number of frames
    """
    if not np.isfinite(sampling_frequency) or sampling_frequency <= 0:
        raise ValueError("sampling_frequency must be finite and positive")
    if not np.isfinite(fmin) or not np.isfinite(fmax) or not 0 < fmin < fmax:
        raise ValueError("fmin and fmax must be finite and satisfy 0 < fmin < fmax")

    signal = np.squeeze(np.asarray(signal, dtype=float))
    if signal.ndim == 2:
        signal = np.nanmedian(signal, axis=0)
    elif signal.ndim != 1:
        raise ValueError("signal must be one-dimensional or a 2D collection of signals")

    num_frames = len(signal)
    if num_frames < 4:
        return None

    finite = np.isfinite(signal)
    if np.count_nonzero(finite) < 4:
        return None
    if not finite.all():
        sample_indices = np.arange(num_frames)
        signal = np.interp(sample_indices, sample_indices[finite], signal[finite])
    scale = max(1.0, np.max(np.abs(signal)))
    if np.ptp(signal) <= np.finfo(float).eps * scale:
        return None

    # --- Detrend ---
    signal = detrend(signal, type='linear')

    # --- Windowing ---
    window = np.hanning(num_frames)
    signal = signal * window

    # --- FFT ---
    Y = np.fft.rfft(signal)
    P = np.abs(Y)**2

    # --- Frequency vector ---
    f = np.fft.rfftfreq(num_frames, d=1/sampling_frequency)

    # --- Physiological band ---
    mask = (f > fmin) & (f < fmax)
    f_sel = f[mask]
    P_sel = P[mask]

    selected_power = np.sum(P_sel)
    if len(P_sel) == 0 or not np.isfinite(selected_power) or selected_power <= 0:
        return None

    # --- Smooth spectrum ---
    P_sel = gaussian_filter1d(P_sel, sigma=2)

    # --- Weighted frequency (robust) ---
    smoothed_power = np.sum(P_sel)
    if not np.isfinite(smoothed_power) or smoothed_power <= 0:
        return None
    f0 = np.sum(f_sel * P_sel) / smoothed_power
    if not np.isfinite(f0) or f0 <= 0:
        return None

    # --- Convert to index ---
    t0 = 1 / f0
    period_frames = int(round(t0 * sampling_frequency))

    return period_frames


def check_validity(signal, sampling_frequency, beat_period=None):
    """
    CHECK_VALIDITY  Check if a temporal signal is periodic and not noise.

        is_valid = check_validity(signal, sampling_frequency)

        INPUTS:
            signal : 1 x N vector, normalized temporal signal of one branch
            sampling_frequency     : sampling frequency in Hz

        OUTPUT:
            is_valid : true if the signal is periodic,
                      false otherwise.

        The function uses the power spectrum of the signal to test:
            - if it has sufficient total energy,
            - if there is a strong dominant frequency,
            - if that frequency lies in a physiological range.
    """

    # ---------------- Parameters ----------------
    purity_threshold = 0.3   # required purity (tune as needed)
    freqRange = (0.5, 2.0)  # Hz, physiological range (30–120 bpm)

    # ---------------- Preprocessing ----------------
    if not np.isfinite(sampling_frequency) or sampling_frequency <= 0:
        raise ValueError("sampling_frequency must be finite and positive")
    signal = np.asarray(signal, dtype=float).ravel()
    if signal.size < 4 or not np.all(np.isfinite(signal)):
        return False
    signal = signal - np.mean(signal)   # remove DC
    numFrames = signal.size

    # ---------------- Power Spectrum ----------------
    Y = np.fft.fft(signal)
    P2 = np.abs(Y / numFrames) ** 2     # power spectrum

    half = numFrames // 2
    P1 = P2[:half + 1].copy()
    if P1.size > 2:
        P1[1:-1] *= 2

    f = sampling_frequency * np.arange(P1.size) / numFrames

    # Restrict to physiological range
    idxRange = (f >= freqRange[0]) & (f <= freqRange[1])
    if not np.any(idxRange):
        return False

    f_local = f[idxRange]
    P_local = P1[idxRange]

    total_power = np.sum(P_local)
    if total_power <= 0:
        return False

    P_local = P_local / total_power   # normalize for purity calc

    # ---- Dominant frequency ----
    idxMax = np.argmax(P_local)
    f_branch = f_local[idxMax]

    # ---- Spectral Purity Metrics ----
    # 1. Energy concentration near dominant frequency
    band = (f_local > f_branch - 0.2) & (f_local < f_branch + 0.2)
    energyConcentration = np.sum(P_local[band])

    # 2. Spectral entropy
    eps = np.finfo(float).eps
    if P_local.size == 1:
        spectralEntropy = 0.0
    else:
        spectralEntropy = -np.sum(P_local * np.log(P_local + eps)) / np.log(P_local.size)
    purityEntropy = 1.0 - spectralEntropy   # invert so 1 = pure, 0 = noisy

    # 3. Combine into final purity score (weighted average)
    purity = 0.7 * energyConcentration + 0.3 * purityEntropy

    is_valid = purity > purity_threshold

    return bool(is_valid)


def get_cycle_templates(signal, beat_period):
    if beat_period is None or not np.isfinite(beat_period) or beat_period <= 0:
        raise ValueError("beat_period must be a finite positive number")
    beat_period = int(beat_period)
    if beat_period < 1:
        raise ValueError("beat_period must be at least one sample")
    n_cycles = len(signal)//beat_period

    cycles = signal[:n_cycles*beat_period].reshape(
        n_cycles,
        beat_period
    )
    return cycles


def get_cycle_template(signal, sampling_freq=None, beat_period=None, return_period=False):
    if beat_period is None:
        if sampling_freq is None:
            raise ValueError("Either sampling_freq or beat_period must be provided.")
        beat_period = compute_period(signal, sampling_freq)
    cycles = get_cycle_templates(signal, beat_period)
    if cycles.shape[0] == 0:
        raise ValueError("signal does not contain a complete cardiac cycle")
    result = np.average(cycles, axis=0)
    if return_period:
        return result, beat_period
    return result


def compute_z(template):
    template = template - np.mean(template)

    H1 = np.fft.rfft(template)[1]

    if np.abs(H1) < 1e-12:
        return np.nan + 1j*np.nan

    return H1 / np.abs(H1)


def get_effective_sampling_frequency(sampling_freq, stride):
    if not np.isfinite(sampling_freq) or sampling_freq <= 0:
        raise ValueError("sampling_freq must be finite and positive")
    if not np.isfinite(stride) or stride <= 0:
        raise ValueError("stride must be finite and positive")
    return sampling_freq / stride
