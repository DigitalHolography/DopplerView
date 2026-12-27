import numpy as np
from dopplerview.cardiac.beats import find_systole_index
import logging

logger = logging.getLogger(__name__)


def compute_diasys(video, pulse_artery, sampling_frequency, pulse_vein=None):
    numFrames = video.shape[0]

    # --- Filter pulse_artery to remove high frequency noise ---

    sys_index_list, _, _ = find_systole_index(
        pulse_artery, sampling_frequency, pulse_vein
    )

    # --- Empty systole case ---
    if sys_index_list is None or len(sys_index_list) == 0:
        logger.warning("Warning: sys_index_list is empty. Skipping systole/diastole.")

        amin = np.argmin(video, axis=2)
        amax = np.argmax(video, axis=2)

        # approximate MATLAB behavior
        M0_Systole_img = np.take_along_axis(video, amax[..., None], axis=0)[..., 0]
        M0_Diastole_img = np.take_along_axis(video, amin[..., None], axis=0)[..., 0]

        return M0_Systole_img, M0_Diastole_img, 

    numSys = len(sys_index_list)
    fpCycle = int(round(numFrames / numSys))

    sysindexes = []
    diasindexes = []

    # ---------------- Diastole ranges ----------------
    for idx in range(numSys):
        try:
            start_idx = max(sys_index_list[idx] + int(round(fpCycle * 0.60)), 0)
            search_end = min(sys_index_list[idx] + int(round(fpCycle * 0.95)), numFrames - 1)

            local = pulse_artery[start_idx:search_end + 1]
            if len(local) == 0:
                continue

            end_rel = np.argmin(local)
            end_idx = start_idx + end_rel

            dias_range = list(range(start_idx, min(end_idx + 1, numFrames)))
            diasindexes.extend(dias_range)

        except Exception:
            pass

    # ---------------- Systole ranges ----------------
    for idx in range(numSys):
        try:
            start_idx = sys_index_list[idx]
            search_end = min(start_idx + int(round(fpCycle * 0.35)), numFrames - 1)

            local = pulse_artery[start_idx:search_end + 1]
            if len(local) == 0:
                continue

            end_rel = np.argmax(local)
            end_idx = start_idx + end_rel

            sys_range = list(range(start_idx, min(end_idx + 1, numFrames)))
            sysindexes.extend(sys_range)

        except Exception:
            pass

    # --- Bounds / uniqueness ---
    sysindexes = sorted(set(i for i in sysindexes if 0 <= i < numFrames))
    diasindexes = sorted(set(i for i in diasindexes if 0 <= i < numFrames))

    logger.info(f"    - Identified {len(sysindexes)} systole frames and {len(diasindexes)} diastole frames.")

    if len(sysindexes) == 0:
        sysindexes = [0]
    if len(diasindexes) == 0:
        diasindexes = [0]

    # --- Mean images ---
    M0_Systole_img, M0_Diastole_img = np.nanmean(video[sysindexes], axis=0), np.nanmean(video[diasindexes], axis=0)

    return M0_Systole_img, M0_Diastole_img, sysindexes, diasindexes, sys_index_list


def compute_diasys_image(video, pulse_artery, sampling_frequency, pulse_vein=None):
    M0_Systole_img, M0_Diastole_img, sysindexes, diasindexes, sys_index_list = compute_diasys(video, pulse_artery, sampling_frequency=sampling_frequency, pulse_vein=pulse_vein)

    diasys_image = M0_Systole_img - M0_Diastole_img
    return diasys_image, sysindexes, diasindexes, M0_Systole_img, M0_Diastole_img, sys_index_list
