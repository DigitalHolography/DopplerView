from dopplerview.pipeline.step import BaseStep
from dopplerview.segmentation import choroidal_av
from dopplerview.processing.spatial import geometry
from dopplerview.segmentation import vessels
from dopplerview.cardiac import templates
from skimage.morphology import dilation
import numpy as np


class ChoroidalAVSegmentationStep(BaseStep):
    requires = {"M0_ff_video", "M0_ff_image_cleaned", "HF_M0_ff", "LF_M0_ff",
                "retinal_artery_mask", "retinal_vein_mask", "correlation_M0",
                "correlation_HF_M0_ff", "optic_disc_center", "choroidal_vessel_mask", "beat_period"}
    produces = {"choroidal_artery_mask", "choroidal_vein_mask", "choroidal_aliased_artery_mask", "choroidal_artery_mask_clean", "choroidal_vein_mask_clean", "choroidal_aliased_artery_mask_clean"}
    name = "choroidal_artery_vein_segmentation"

    def _relevant_config(self, ctx):
        return {
            "ChoroidalSegmentationMethod": ctx.dopplerview_config["Mask"].get(
                "ChoroidalSegmentationMethod", "clustering"),
            "sampling_freq": ctx.holodoppler_config.get("sampling_freq", 37037),
            "batch_stride": ctx.holodoppler_config.get("batch_stride", 256),
        }
    
    def clean_vessel_mask(self, raw_mask, ctx):
        params = ctx.dopplerview_config["Mask"]

        diaphragm_radius = params.get("DiaphragmRadius", 0.45)
        h, w = raw_mask.shape
        mask_diaphragm = geometry.disk_mask(h, w, diaphragm_radius)

        clean_mask = raw_mask & mask_diaphragm

        # If optic disc center is available, remove vessels in the center region
        optic_disc_center = ctx.require("optic_disc_center")
        if optic_disc_center is not None:
            mask_center = ctx.require("optic_disc_mask")
            clean_mask = clean_mask & ~mask_center

            # If optic disc center is available, retinal masks should be valid, and can be removed
            retinal_artery_mask = ctx.require("retinal_artery_mask")
            retinal_vein_mask = ctx.require("retinal_vein_mask")
            retinal_vessel_mask = retinal_artery_mask | retinal_vein_mask
            dilated_retinal_vessel_mask = dilation(retinal_vessel_mask)
            clean_mask = clean_mask & ~dilated_retinal_vessel_mask

        return clean_mask
    
    def get_retinal_artery_mask(self, ctx):
        # If the retinal artery mask is valid, return it
        if ctx.require("retinal_artery_mask") is not None:
            if ctx.require("retinal_artery_mask").sum() > 0 and ctx.require("optic_disc_center") is not None:
                return ctx.require("retinal_artery_mask")

        corr_HF = ctx.require("correlation_HF_M0_ff")
        corr_M0 = ctx.require("correlation_M0")

        retinal_artery_mask = (corr_HF > 0.3) | (corr_M0 > 0.35)

        return retinal_artery_mask
    
    def get_retinal_vein_mask(self, ctx):
        # If the retinal vein mask is valid, return it
        if ctx.require("retinal_vein_mask") is not None:
            if ctx.require("retinal_vein_mask").sum() > 0 and ctx.require("optic_disc_center") is not None:
                return ctx.require("retinal_vein_mask")

        return np.zeros_like(ctx.require("M0_ff_image_cleaned"), dtype=np.uint8)

    def get_masks(self, ctx):
        method = ctx.dopplerview_config["Mask"].get("ChoroidalSegmentationMethod", "threshold")
        self.logger.info("Choroidal segmentation method: %s", method)
        if method == "clustering":
            return self.get_masks_cluster(ctx)
        if method == "threshold":
            return self.get_masks_threshold(ctx)
        raise ValueError(f"Unknown ChoroidalSegmentationMethod: {method}")

    def get_masks_cluster(self, ctx):
        vessel_mask = ctx.require("choroidal_vessel_mask").astype(bool)
        center = ctx.get("optic_disc_center")
        video = ctx.require("M0_ff_video")
        high = ctx.require("HF_M0_ff")
        low = ctx.require("LF_M0_ff")
        config = ctx.holodoppler_config
        frequency = templates.get_effective_sampling_frequency(
            config.get("sampling_freq", 37037), config.get("batch_stride", 256))
        return choroidal_av.segment_by_clustering(
            vessel_mask, center, video, high, low, frequency,
            ctx.require("beat_period"), ctx.require("retinal_artery_mask"),
        )

    def get_masks_threshold(self, ctx):
        # Get artery and vein masks based on the correlation of the M0 and its high frequencies with the retinal aterial signal.
        # The choroidal vessels can be identified as three types:
        # - arteries with positive correlation with the retinal arteries
        # - veins with negative correlation with the retinal arteries, less present in the high frequency signal
        # - aliased arteries with almost perfect negative correlation with the retinal arteries, dominant in the high frequency signal

        corr_M0 = ctx.require("correlation_M0")
        corr_HF = ctx.require("correlation_HF_M0_ff")

        # Missing HF evidence cannot distinguish aliased arteries from veins.
        if corr_HF is None or not np.isfinite(corr_HF).any():
            raise ValueError("Choroidal A/V segmentation requires a usable HF band: "
                             "correlation_HF_M0_ff has no finite values. Check the HD frequency bands.")

        retinal_artery_mask = self.get_retinal_artery_mask(ctx)
        retinal_vein_mask = self.get_retinal_vein_mask(ctx)
        return choroidal_av.segment_by_threshold(
            corr_M0, corr_HF, retinal_artery_mask, retinal_vein_mask, ctx.parallel, self.logger
        )

    def run(self, ctx):
        choroidal_artery_mask, choroidal_vein_mask, choroidal_aliased_artery_mask = self.get_masks(ctx)

        ctx.set("choroidal_artery_mask", choroidal_artery_mask)
        ctx.set("choroidal_vein_mask", choroidal_vein_mask)
        ctx.set("choroidal_aliased_artery_mask", choroidal_aliased_artery_mask)

        ctx.output_manager.save_overlay(self.name, "overlay", ctx.require("M0_ff_image_cleaned"), [choroidal_artery_mask, choroidal_vein_mask, choroidal_aliased_artery_mask], colors=[(0, 0, 255), (255, 0, 0), (0, 255, 0)])

        choroidal_artery_mask_clean = self.clean_vessel_mask(choroidal_artery_mask, ctx)
        choroidal_vein_mask_clean = self.clean_vessel_mask(choroidal_vein_mask, ctx)
        choroidal_aliased_artery_mask_clean = self.clean_vessel_mask(choroidal_aliased_artery_mask, ctx)

        ctx.set("choroidal_artery_mask_clean", choroidal_artery_mask_clean)
        ctx.set("choroidal_vein_mask_clean", choroidal_vein_mask_clean)
        ctx.set("choroidal_aliased_artery_mask_clean", choroidal_aliased_artery_mask_clean)
        
        ctx.output_manager.save_overlay(self.name, "overlay_clean", ctx.require("M0_ff_image_cleaned"), [choroidal_artery_mask_clean, choroidal_vein_mask_clean, choroidal_aliased_artery_mask_clean], colors=[(0, 0, 255), (255, 0, 0), (0, 255, 0)])
