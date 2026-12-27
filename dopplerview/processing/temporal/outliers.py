import numpy as np
from scipy.signal import savgol_filter
from scipy.ndimage import uniform_filter1d, median_filter


def detect_global_drop(signal, drop_threshold=0.1):
    baseline = np.median(signal[:len(signal)//2])
    return signal < (1 - drop_threshold) * baseline


def detect_outliers_model_based(signal, window=31, poly=3, threshold=3):
    smooth = savgol_filter(signal, window, poly)
    
    residual = signal - smooth
    
    # robust scale
    mad = np.median(np.abs(residual))
    sigma = 1.4826 * mad if mad > 0 else np.std(residual)
    
    mask = np.abs(residual) > threshold * sigma
    
    return mask, smooth


def detect_outliers_derivative(signal, threshold=3):
    deriv = np.diff(signal, prepend=signal[0])
    
    mad = np.median(np.abs(deriv))
    sigma = 1.4826 * mad if mad > 0 else np.std(deriv)
    
    mask = np.abs(deriv) > threshold * sigma
    return mask


def hampel_filter(signal, window=11, n_sigmas=3):
    # Local median
    med = median_filter(signal, size=window, mode='nearest')
    
    # Local MAD
    abs_dev = np.abs(signal - med)
    mad = median_filter(abs_dev, size=window, mode='nearest')
    
    # Scale factor for Gaussian consistency
    sigma = 1.2 * mad
    
    # Avoid division issues
    sigma[sigma == 0] = np.median(sigma[sigma > 0]) if np.any(sigma > 0) else 1.0
    
    # Outlier mask
    outliers = abs_dev > n_sigmas * sigma
    
    return outliers, med


def detect_outliers_moving_median(signal, window=5, threshold_factor=2.0):
    padded = np.pad(signal, (window//2,), mode='edge')
    mov_median = uniform_filter1d(padded, size=window, mode='nearest')[window//2:-(window//2)]
    deviation = np.abs(signal - mov_median)
    mad = np.median(deviation)
    return deviation > threshold_factor * mad if mad != 0 else np.zeros_like(signal, dtype=bool)


def remove_outliers(video, outlier_mask):
    """Replace outlier frames with NaN in a ``(T, H, W)`` video."""
    video = np.asarray(video)
    outlier_mask = np.asarray(outlier_mask, dtype=bool)
    if video.ndim != 3:
        raise ValueError("video must have shape (T, H, W)")
    if outlier_mask.ndim != 1 or outlier_mask.size != video.shape[0]:
        raise ValueError("outlier_mask must be one-dimensional with one value per frame")

    if np.issubdtype(video.dtype, np.inexact):
        cleaned_video = video.copy()
    else:
        cleaned_video = video.astype(float)
    cleaned_video[outlier_mask, :, :] = np.nan
    return cleaned_video


def local_percentile_outliers(signal, window=31, lower=5, upper=95, thresh=1.5):
    n = len(signal)
    mask = np.zeros(n, dtype=bool)
    
    half = window // 2
    
    for i in range(n):
        start = max(0, i - half)
        end = min(n, i + half + 1)
        
        w = signal[start:end]
        
        p_low = np.percentile(w, lower)
        p_high = np.percentile(w, upper)
        
        # robust range
        r = p_high - p_low
        
        if r == 0:
            continue
        
        if signal[i] < p_low * (1/thresh) or signal[i] > p_high * thresh:
            mask[i] = True
            
    return mask
