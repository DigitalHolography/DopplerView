from dopplerview.pipeline.step import BaseStep
from dopplerview.cardiac import beats
from dopplerview.cardiac import templates
from dopplerview.cardiac import temporal_cues
from dopplerview.processing.temporal import filtering
from dopplerview.processing import correlation
from dopplerview.processing import signals as signal_extraction
import dopplerview.utils.image_utils as image_utils

import numpy as np


class ComputeTemporalCuesStep(BaseStep):
    requires = {
        "M0_ff_video",
        "pre_artery_mask",
        "pre_vein_mask",
        "choroidal_vessel_mask",
        "LF_M0_ff",
        "HF_M0_ff",
        "band_ratio_ff",
    }
    produces = {"correlation_M0", "diasys_image", "pre_arterial_pulse", "choroidal_pulse", "pre_arterial_pulse_filtered", "choroidal_pulse_filtered", "pre_arterial_pulse_cleaned", "pre_venous_pulse", "pre_venous_pulse_filtered", "M0_ff_image_cleaned", "beat_period", "systole_image", "diastole_image", "systole_index_list", "correlation_LF_M0_ff", "correlation_HF_M0_ff", "correlation_band_ratio_ff", "diasys_LF_M0_ff", "diasys_HF_M0_ff", "diasys_band_ratio_ff"}
    name = "temporal_cues"

    def _relevant_config(self, ctx):
        return {"sampling_freq": ctx.holodoppler_config.get("sampling_freq", 37037),
                "batch_stride": ctx.holodoppler_config.get("batch_stride", 256)}

    def run(self, ctx):
        video = ctx.require("M0_ff_video")
        pre_artery_mask = ctx.require("pre_artery_mask")
        pre_vein_mask = ctx.require("pre_vein_mask")
        choroidal_vessel_mask = ctx.require("choroidal_vessel_mask")

        # --- Get pulses from masks ---

        if not np.any(pre_artery_mask):
            raise RuntimeError("Cannot compute temporal cues: the preliminary artery mask is empty")
        arterial_pulse = signal_extraction.get_pulse_from_mask(video, pre_artery_mask)
        venous_pulse = (
            signal_extraction.get_pulse_from_mask(video, pre_vein_mask)
            if np.any(pre_vein_mask)
            else np.zeros(video.shape[0], dtype=float)
        )
        choroidal_pulse = (
            signal_extraction.get_pulse_from_mask(video, choroidal_vessel_mask)
            if np.any(choroidal_vessel_mask)
            else np.zeros(video.shape[0], dtype=float)
        )
        ctx.set("pre_arterial_pulse", arterial_pulse)
        ctx.set("pre_venous_pulse", venous_pulse)
        ctx.set("choroidal_pulse", choroidal_pulse)

        # --- Filter pulses to remove high frequency noise ---

        fs = ctx.holodoppler_config.get("sampling_freq", 37037)
        stride = ctx.holodoppler_config.get("batch_stride", 256)

        sampling_frequency = templates.get_effective_sampling_frequency(fs, stride)

        arterial_pulse_filtered = filtering.get_filtered_pulse(arterial_pulse, sampling_frequency)
        venous_pulse_filtered = filtering.get_filtered_pulse(venous_pulse, sampling_frequency)
        choroidal_pulse_filtered = filtering.get_filtered_pulse(choroidal_pulse, sampling_frequency)
        ctx.set("pre_arterial_pulse_filtered", arterial_pulse_filtered)
        ctx.set("pre_venous_pulse_filtered", venous_pulse_filtered)
        ctx.set("choroidal_pulse_filtered", choroidal_pulse_filtered)

        # --- Remove bad beats from arterial pulse by comparing to median beat pattern ---

        beat_period_frames = templates.compute_period(arterial_pulse_filtered, sampling_frequency)
        if beat_period_frames is None:
            raise RuntimeError(
                "Cannot compute temporal cues: no cardiac period was detected in the arterial pulse"
            )
        ctx.set("beat_period", beat_period_frames)
        beat_period_time = beat_period_frames / sampling_frequency
        bpm = 60 / beat_period_time
        self.logger.info(f"    - Arterial heartbeat period: {beat_period_time:.2f} seconds ({beat_period_frames} frames) -> {bpm:.2f} bpm.")

        if len(arterial_pulse_filtered) // beat_period_frames < 3 :
            self.logger.warning(f"    - Not enough beats detected in arterial pulse for reliable outlier removal (only {len(arterial_pulse_filtered) // beat_period_frames} beat(s) detected). Skipping beat cleaning.")
            arterial_pulse_cleaned = arterial_pulse_filtered
            video_cleaned = video
        else:
            arterial_pulse_cleaned, video_cleaned, beat_signal, median_beat, peaks = beats.remove_bad_beats_on_video(arterial_pulse_filtered, video, beat_period_frames, threshold=0.8)
            ctx.output_manager.output("pulse_analysis", f"outlier removal", (arterial_pulse_filtered, beat_signal), "signal", options={"multiple_signals": True, "legend": ["Original Signal", "beat signal"]})
            ctx.output_manager.output("pulse_analysis", f"median beat", median_beat, "signal")
            ctx.output_manager.output("pulse_analysis", f"peaks", (arterial_pulse_filtered, peaks), "signal", options={"scatter": True})
            if (len(arterial_pulse_filtered) - len(arterial_pulse_cleaned)) > (len(arterial_pulse_filtered) / 2):
                self.logger.info(f"    - Outlier frames removal cancelled, as it would remove {len(arterial_pulse_filtered) - len(arterial_pulse_cleaned)}/{len(arterial_pulse_filtered)} frames.")
                arterial_pulse_cleaned, video_cleaned = arterial_pulse_filtered, video  # Revert to original if too many frames would be removed
            else: 
                self.logger.info(f"    - Removed {len(arterial_pulse_filtered) - len(arterial_pulse_cleaned)} frames due to low correlation with median arterial pulse beat pattern")

        ctx.set("pre_arterial_pulse_cleaned", arterial_pulse_cleaned)
        M0_ff_image_cleaned = image_utils.normalize_to_uint8(np.mean(video_cleaned, axis=0))
        ctx.set("M0_ff_image_cleaned", M0_ff_image_cleaned)

        # --- Compute correlation map with filtered pulses ---

        correlation_artery = correlation.compute_correlation(video_cleaned, arterial_pulse_cleaned)
        ctx.set("correlation_M0", correlation_artery)
        ctx.output_manager.output("pulse_analysis", f"correlation map RGB", correlation_artery, "image", options={"blue_gray_red": True, "M0_ff_image": M0_ff_image_cleaned})

        # --- Accumulate frames at the systolic and diastolic peaks of the filtered pulses ---
        
        diasys, sysindexes, diasindexes, systole, diastole, sys_index_list = temporal_cues.compute_diasys_image(video_cleaned, arterial_pulse_cleaned, sampling_frequency)
        ctx.output_manager.output("pulse_analysis", f"diasys image RGB", diasys, "image", options={"blue_gray_red": True, "M0_ff_image": M0_ff_image_cleaned})
        ctx.output_manager.output("pulse_analysis", f"diasys plot", (arterial_pulse_cleaned, sysindexes), "signal", options={"scatter": True})

        ctx.set("systole_index_list", sys_index_list)
        ctx.set("diasys_image", diasys)
        ctx.set("systole_image", systole)
        ctx.set("diastole_image", diastole)

        # --- Repeat for LF_M0_ff, HF_M0_ff, and band_ratio_ff if they exist in the context ---

        LF_M0_ff = ctx.require("LF_M0_ff")
        if LF_M0_ff is not None:
            correlation_LF_M0_ff = correlation.compute_correlation(LF_M0_ff, arterial_pulse_filtered)
            M0_Systole_img, M0_Diastole_img = np.nanmean(LF_M0_ff[sysindexes], axis=0), np.nanmean(LF_M0_ff[diasindexes], axis=0)
            diasys_LF_M0_ff = M0_Systole_img - M0_Diastole_img
        else:
            correlation_LF_M0_ff = None
            diasys_LF_M0_ff = None
        ctx.set("correlation_LF_M0_ff", correlation_LF_M0_ff)
        ctx.set("diasys_LF_M0_ff", diasys_LF_M0_ff)

        HF_M0_ff = ctx.require("HF_M0_ff")
        if HF_M0_ff is not None:
            correlation_HF_M0_ff = correlation.compute_correlation(HF_M0_ff, arterial_pulse_filtered)
            M0_Systole_img, M0_Diastole_img = np.nanmean(HF_M0_ff[sysindexes], axis=0), np.nanmean(HF_M0_ff[diasindexes], axis=0)
            diasys_HF_M0_ff = M0_Systole_img - M0_Diastole_img
        else:
            correlation_HF_M0_ff = None
            diasys_HF_M0_ff = None
        ctx.set("correlation_HF_M0_ff", correlation_HF_M0_ff)
        ctx.set("diasys_HF_M0_ff", diasys_HF_M0_ff)

        band_ratio_ff = ctx.require("band_ratio_ff")
        if band_ratio_ff is not None:
            correlation_band_ratio_ff = correlation.compute_correlation(band_ratio_ff, arterial_pulse_filtered)
            M0_Systole_img, M0_Diastole_img = np.nanmean(band_ratio_ff[sysindexes], axis=0), np.nanmean(band_ratio_ff[diasindexes], axis=0)
            diasys_band_ratio_ff = M0_Systole_img - M0_Diastole_img
        else:
            correlation_band_ratio_ff = None
            diasys_band_ratio_ff = None
        ctx.set("correlation_band_ratio_ff", correlation_band_ratio_ff)
        ctx.set("diasys_band_ratio_ff", diasys_band_ratio_ff)
