from dopplerview.pipeline.step import BaseStep
from dopplerview.segmentation import vessels
from dopplerview.cardiac import beats
from dopplerview.cardiac import branches
from dopplerview.cardiac import templates
from dopplerview.segmentation import pre_masks
from functools import partial

import numpy as np


class PreArteryMaskStep(BaseStep):
    requires = {"M0_ff_video", "M0_ff_image", "retinal_vessel_mask", "optic_disc_center"}
    produces = {"labeled_vessels", "pre_artery_mask", "branch_signals", "pre_vein_mask"}
    name = "pre_artery_mask"

    def _relevant_config(self, ctx):
        return {
            "sampling_freq": ctx.holodoppler_config.get("sampling_freq", 37037),
            "batch_stride": ctx.holodoppler_config.get("batch_stride", 256),
            "PreMaskMethod": ctx.dopplerview_config.get("Mask").get("PreMaskMethod", "clustering"),
            "CorrectBranchSignals": ctx.dopplerview_config.get("Mask").get("CorrectBranchSignals", True),
            }

    def run(self, ctx):
        video = ctx.get("M0_ff_video")
        vessel_mask = ctx.get("retinal_vessel_mask")
        optic_disc_center = ctx.get("optic_disc_center")

        fs = ctx.holodoppler_config.get("sampling_freq", 37037)
        stride = ctx.holodoppler_config.get("batch_stride", 256)

        sampling_frequency = templates.get_effective_sampling_frequency(fs, stride)
        
        self.logger.info(f"    - Camera sampling frequency: {fs} Hz, batch stride: {stride}. Effective sampling frequency after accounting for batch stride: {sampling_frequency:.2f} Hz")

        # --- Step 1: Separate mask into branches ---
        if optic_disc_center is not None:
            labeled_vessels, _ = vessels.get_labeled_vessels(vessel_mask, *optic_disc_center) 
            if len(np.unique(labeled_vessels)) <= 1:
                self.logger.warning("    - No branches detected in the retinal vessel mask. Might be due to faulty optic disc detection. Trying to label vessels without optic disc center.")

        if optic_disc_center is None or len(np.unique(labeled_vessels)) <= 1: 
            labeled_vessels, _ = vessels.get_labeled_vessels(vessel_mask, mask_optic_disc=False) # If optic disc center is not available or if no branches were detected, label vessels without using optic disc center
        ctx.set("labeled_vessels", labeled_vessels)

        if len(np.unique(labeled_vessels)) <= 1:
            self.logger.warning("    - No branches detected in the retinal vessel mask. Use vessel mask as pre-mask.")
            ctx.set("pre_artery_mask", vessel_mask)
            ctx.set("pre_vein_mask", np.zeros_like(labeled_vessels))
            ctx.set("branch_signals", np.zeros((0, video.shape[0])))
            return

        # --- Step 2: Compute mean temporal signal for each branch ---
        # ctx.output_manager.output("pulse_analysis", "M0_ff_video", video, "video")
        signals = branches.get_filtered_branch_signals(video, labeled_vessels, sampling_frequency)
        ctx.output_manager.output("pulse_analysis", "labeled_vessels", labeled_vessels, "labeled_mask")
        branch_means = np.nanmean(signals, axis=1, keepdims=True)
        branch_means[~np.isfinite(branch_means)] = 0
        centered_signals = signals - branch_means
        centered_signals[~np.isfinite(centered_signals)] = 0
        branch_stds = centered_signals.std(axis=1, keepdims=True)
        degenerate_branches = ~np.isfinite(branch_stds) | (branch_stds <= np.finfo(float).eps)
        if np.any(degenerate_branches):
            self.logger.warning(
                f"    - {np.count_nonzero(degenerate_branches)} branch signal(s) have no usable temporal variation."
            )
            branch_stds[degenerate_branches] = 1
        signals_n = centered_signals / branch_stds
        ctx.set("branch_signals", signals_n)

        # --- Step 3: Correct signals by aligning with median heartbeat ---
        correct_branch_signals = ctx.dopplerview_config.get("Mask").get("CorrectBranchSignals", True)
        if correct_branch_signals:
            beat_period_frames = templates.compute_period(signals_n, sampling_frequency)
            if beat_period_frames is None:
                self.logger.warning(
                    "    - Could not estimate a cardiac period from branch signals. Skipping signal correction."
                )
            else:
                beat_period_time = beat_period_frames / sampling_frequency
                bpm = 60 / beat_period_time

                self.logger.info(f"    - Median heartbeat period: {beat_period_time:.2f} seconds ({beat_period_frames} frames) -> {bpm:.2f} bpm.")
                func = partial(beats.correct_signal_with_heartbeat, beat_period=beat_period_frames, k=5)
                corrected_signals = np.asarray(ctx.parallel.map(
                    func,
                    signals_n,
                    task_name="branch signal correction",
                ))
                branch_ids = np.unique(labeled_vessels)
                branch_ids = branch_ids[branch_ids > 0]
                for signal_index, branch_id in enumerate(branch_ids):
                    ctx.output_manager.output("pulse_analysis", f"branch_{branch_id}_corrected", (signals_n[signal_index, :], corrected_signals[signal_index, :]), "signal", options={"multiple_signals": True, "legend": ["Original Signal", "Corrected Signal"]})

                signals_n = corrected_signals

        # --- Step 4: Pre-classify arteries and veins using systolic gradient ---
        pre_mask_method = ctx.dopplerview_config.get("Mask").get("PreMaskMethod", "clustering")
        if pre_mask_method not in ["clustering", "gradient"]:
            self.logger.info(f"Warning: Invalid PreMaskMethod {pre_mask_method}, defaulting to clustering.")
            pre_mask_method = "clustering"
        if pre_mask_method == "clustering":
            try:
                self.logger.info("    - Pre-classifying arteries and veins using clustering on the first harmonic of branch signals in the complex domain")
                pre_artery_mask, pre_vein_mask, labels, z = pre_masks.compute_pre_masks_by_clustering(signals_n, labeled_vessels, sampling_frequency)
                ctx.output_manager.save_clusterization("pulse_analysis", "pre_mask_clusterization", labels, z)
            except Exception as e:
                self.logger.warning(f"Error occurred while pre-classifying with clustering: {e}. Falling back to gradient method.")
                pre_mask_method = "gradient"
        if pre_mask_method == "gradient":
            self.logger.info("    - Pre-classifying arteries and veins using systolic gradient")
            pre_artery_mask, pre_vein_mask = pre_masks.compute_pre_masks_by_systolic_gradient(signals_n, labeled_vessels, sampling_frequency)
        ctx.output_manager.save_overlay("pulse_analysis", "av_overlay_pre_masks", ctx.require("M0_ff_image"), [pre_artery_mask, pre_vein_mask])
        ctx.set("pre_artery_mask", pre_artery_mask)
        ctx.set("pre_vein_mask", pre_vein_mask)
