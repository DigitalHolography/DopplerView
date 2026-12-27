import numpy as np

from dopplerview.cardiac import arterial_waveform
from dopplerview.pipeline.step import BaseStep

class ArterialWaveformAnalysisStep(BaseStep):
    name = "arterial_waveform_analysis"
    requires = {"retinal_artery_velocity_signal"}
    produces = {"retinal_artery_velocity_signal_filtered","retinal_artery_velocity_signal_filtered_perbeat","beat_indices","time_per_beat"}

    def _relevant_config(self, ctx):
        return {"sampling_freq": ctx.holodoppler_config.get("sampling_freq", 37037),
                "stride" : ctx.holodoppler_config.get("batch_stride", 256)}
    
    def run(self, ctx):
        # ---- Requires ----
        sig = ctx.require("retinal_artery_velocity_signal")
        fs = ctx.holodoppler_config.get("sampling_freq", 37037)
        stride = ctx.holodoppler_config.get("batch_stride", 256)

        peaks, sig_filtered = arterial_waveform.find_systole_index(sig)

        sig_perbeat = arterial_waveform.slice_interp_beats(peaks, sig_filtered)

        ctx.set("retinal_artery_velocity_signal_filtered_perbeat",sig_perbeat)
        ctx.set("retinal_artery_velocity_signal_filtered",sig_filtered)
        ctx.set("beat_indices", peaks)
        ctx.set("time_per_beat", np.diff(peaks) * stride/fs) # TODO parametrize look for params
