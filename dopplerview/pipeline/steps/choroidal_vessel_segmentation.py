from dopplerview.processing.spatial.geometry import disk_mask
from skimage.filters import frangi
from dopplerview.pipeline.steps.vessel_segmentation import VesselSegmentationStep


class ChoroidalVesselSegmentationStep(VesselSegmentationStep):
    name = "choroidal_vessel_segmentation"
    requires = {"M0_ff_image", "retinal_vessel_mask"}
    produces = {"choroidal_vessel_mask", "choroidal_vessel_mask_raw", "vessel_mask_raw"}

    def _relevant_config(self, ctx):
        params = ctx.dopplerview_config["Mask"]
        d = {"DiaphragmRadius": params.get("DiaphragmRadius", 0.45), "CenterRadius": params.get("CenterRadius", 0.1)}
        return d

    def frangi_segmentation(self, ctx):
        # Placeholder for traditional Frangi filter-based segmentation

        image = ctx.require("M0_ff_image")
        vesselness = frangi(image)
        mask = ~vesselness.astype(bool)

        return mask
    
    def clean_vessel_mask(self, raw_mask, ctx):
        params = ctx.dopplerview_config["Mask"]

        diaphragm_radius = params.get("DiaphragmRadius", 0.45)
        h, w = raw_mask.shape
        mask_diaphragm = disk_mask(h, w, diaphragm_radius)

        clean_mask = raw_mask & mask_diaphragm

        return clean_mask

    def get_vessel_mask(self, ctx):
        vessel_mask = self.frangi_segmentation(ctx)
        retinal_vessel_mask = ctx.require("retinal_vessel_mask")

        ctx.set("vessel_mask_raw", vessel_mask)

        choroidal_vessel_mask = vessel_mask & ~retinal_vessel_mask
        return choroidal_vessel_mask
    
    def run(self, ctx):
        # ---- Segmentation ----
        raw_mask = self.get_vessel_mask(ctx)

        # ---- Postprocessing ----
        clean_mask = self.clean_vessel_mask(raw_mask, ctx)

        ctx.set("choroidal_vessel_mask_raw", raw_mask)
        ctx.set("choroidal_vessel_mask", clean_mask)
