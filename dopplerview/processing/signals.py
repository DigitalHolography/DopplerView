import numpy as np



def get_pulse_from_mask(video, mask):
    """
    Get the pulse signal from the video using the provided mask.

    Parameters:
        video (np.ndarray): 3D array of shape (T, H, W)
        mask (np.ndarray): 2D binary mask of shape (H, W)
    Returns:
        pulse (np.ndarray): 1D array of length T representing the pulse signal
    """
    video = np.asarray(video)
    mask = np.asarray(mask, dtype=bool)
    if video.ndim != 3:
        raise ValueError("video must have shape (T, H, W)")
    if mask.shape != video.shape[1:]:
        raise ValueError(
            f"mask shape {mask.shape} does not match video spatial shape {video.shape[1:]}"
        )
    num_mask_pixels = np.count_nonzero(mask)
    if num_mask_pixels == 0:
        raise ValueError("mask must contain at least one selected pixel")

    pulse = np.empty(video.shape[0], dtype=video.dtype)
    frame_scratch = np.empty(video.shape[1:], dtype=video.dtype)
    for index, frame in enumerate(video):
        # Preserve the former multiply-and-reduce ordering exactly while
        # reducing temporary storage from a full video to one frame.
        np.multiply(frame, mask, out=frame_scratch)
        pulse[index] = np.nansum(frame_scratch)
    pulse = pulse / num_mask_pixels
    return pulse
