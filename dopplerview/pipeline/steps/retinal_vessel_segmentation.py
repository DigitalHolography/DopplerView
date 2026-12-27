from dopplerview.segmentation.vessels import clean_vessel_mask
from skimage.filters import frangi
from dopplerview.pipeline.steps.vessel_segmentation import VesselSegmentationStep


class RetinalVesselSegmentationStep(VesselSegmentationStep):
    name = "retinal_vessel_segmentation"
    requires = {"M0_ff_image", "optic_disc_center"}
    produces = {"retinal_vessel_mask", "vessel_segmentation_logits"}

    def _relevant_config(self, ctx):
        params = ctx.dopplerview_config["Mask"]
        d = { "VesselSegmentationMethod": params["VesselSegmentationMethod"],
                 "DiaphragmRadius": params.get("DiaphragmRadius", 0.45),
                 "CenterRadius": params.get("CenterRadius", 0.1),
                 "retinal_vessel_segmentation_model": ctx.get_current_model_name_for_task(self.name)
        }
        return d

    def frangi_segmentation(self, ctx):
        # Placeholder for traditional Frangi filter-based segmentation

        image = ctx.require("M0_ff_image")
        vesselness = frangi(image)
        mask = ~vesselness.astype(bool)

        return mask

    def deep_segmentation(self, ctx):
        model = ctx.get_current_model_for_task(self.name)
        logits = model.predict_from_context(ctx)
        mask = logits > 0.5

        ctx.set("vessel_segmentation_logits", logits)

        return mask
    
    def clean_vessel_mask(self, raw_mask, ctx):
        optic_disc_center = ctx.require("optic_disc_center")
        if optic_disc_center is None:
            self.logger.warning("    - Optic disc center not available. Skipping mask cleaning.")
            return raw_mask
        height, width = raw_mask.shape
        optic_disc_center = (optic_disc_center[0] / width, optic_disc_center[1] / height)

        params = ctx.dopplerview_config["Mask"]

        clean_mask = clean_vessel_mask(
            raw_mask,
            image_shape=raw_mask.shape,
            optic_disc_center=optic_disc_center,
            diaphragm_radius=params.get("DiaphragmRadius", 0.45),
            connect_radius=params.get("CenterRadius", 0.1),
            tolerance=0
        )

        return clean_mask

    def get_vessel_mask(self, ctx):
        method = ctx.dopplerview_config.get("Mask", "").get("VesselSegmentationMethod", "AI")

        if method == "AI":
            self.logger.info("    - Use deep learning model for vessel segmentation.")
            mask = self.deep_segmentation(ctx)
            ctx.output_manager.output(self.name, "mask", mask, "mask")
            if mask.sum() == 0:
                self.logger.warning("    - No vessels detected in the retinal vessel mask using deep model. Fallback to Frangi filter.")
                method = "frangi"
            else:
                return mask

        if method == "frangi":
            self.logger.info("    - Use Frangi filter for vessel segmentation.")
            return self.frangi_segmentation(ctx)
        
    def run(self, ctx):
        # ---- Segmentation ----
        raw_mask = self.get_vessel_mask(ctx)

        # ---- Postprocessing ----
        clean_mask = self.clean_vessel_mask(raw_mask, ctx)

        ctx.set("retinal_vessel_mask", clean_mask)

        ctx.output_manager.output(self.name, "retinal_vessel_mask", clean_mask, "mask")
