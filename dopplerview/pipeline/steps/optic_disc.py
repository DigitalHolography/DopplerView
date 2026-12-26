import cv2

from dopplerview.pipeline.step import BaseStep
from dopplerview.segmentation import process_masks

import numpy as np

class OpticDiscSegmentationStep(BaseStep):
    requires = {"M0_ff_image", "M1_image"}
    produces = {"optic_disc_mask", "optic_disc_center", "optic_disc_width", "optic_disc_height"}
    name = "optic_disc_segmentation"
    model_tasks = {"optic_disc_detection"}

    def _relevant_config(self, ctx):
        params = ctx.dopplerview_config["Mask"]
        return { 
            "OpticDiskDetectorMethod": params.get("OpticDiskDetectorMethod"),
            "optic_disc_segmentation_model": ctx.get_current_model_name_for_task(self.name)}
    
    def deep_detection(self, ctx):
        try:
            model = ctx.get_current_model_for_task("optic_disc_detection")
        except Exception as e:
            self.logger.error(f"    - Error retrieving optic disc detection model: {e}.")
            raise

        boxes = model.predict_from_context(ctx)
        bestbox = boxes[np.argmax(boxes[:, 4])]
        ctx.output_manager.save_optic_disc_detections(self.name, "optic_disc_detection", boxes, ctx)
        
        # Keep detections above confidence threshold
        if bestbox[4] < 0.5:
            raise ValueError(
                "No confident bounding box found."
            )

        x_center, y_center, diameter_x, diameter_y = bestbox[:4]
        center = (int(x_center), int(y_center))

        self.logger.info(f"    - Optic disc center detected at: {center}")


        return (x_center, y_center), diameter_x, diameter_y
    
    def moment1_detection(self, ctx):
        M1 = ctx.require("M1_image")
        # Implement optic disc detection using M1 moments
        y_center, x_center = np.unravel_index(np.argmax(M1), M1.shape)
        diameter_x = diameter_y = 100  # Example diameter, adjust as needed

        return (x_center, y_center), diameter_x, diameter_y
        
    def return_image_center(self, ctx):
        image = ctx.require("M0_ff_image")
        height, width = image.shape
        x_center = width // 2
        y_center = height // 2
        diameter_x = diameter_y = 100  # Example diameter, adjust as needed

        return (x_center, y_center), diameter_x, diameter_y
    
    def YOLO_segmentation(self, ctx):
        M0 = ctx.get("M0_ff_image")
        model = ctx.get_current_model_for_task(self.name)

        predictions = model.predict_from_context(ctx)
        scores = predictions[:, 4]
        ctx.output_manager.save_optic_disc_detections(self.name, "optic_disc_segmentation", predictions, ctx)

        best_idx = np.argmax(scores)

        # Keep detections above confidence threshold
        if scores[best_idx] < 0.05:
            raise ValueError(
                "No confident detections found."
            )

        cx, cy, width, height = predictions[best_idx, :4]

        rx = width / 2
        ry = height / 2

        if rx <= 0 or ry <= 0:
            self.logger.warning(
                "Optic disc segmentation: invalid ellipse dimensions."
            )
            raise ValueError("Optic disc segmentation: invalid ellipse dimensions.")

        Y, X = np.indices(M0.shape)

        optic_disk_mask = (
            ((X + 1 - cx) ** 2) / (rx ** 2)
            + ((Y + 1 - cy) ** 2) / (ry ** 2)
        ) <= 1

        return optic_disk_mask
    
    def deep_segmentation(self, ctx):
        model_name = ctx.get_current_model_name_for_task(self.name)
        if "yolo" in model_name.lower():
            self.logger.info("    - Using YOLO-based optic disc segmentation.")
            mask = self.YOLO_segmentation(ctx)
            return mask
        exception_message = f"Unsupported optic disc segmentation model: {model_name}"
        self.logger.error(exception_message)
        raise ValueError(exception_message)

    def run(self, ctx):
        optic_disc_detection_method = ctx.dopplerview_config.get("Mask", {}).get("OpticDiskDetectorMethod", "deep")

        M0_shape = ctx.require("M0_ff_image").shape

        if optic_disc_detection_method == "deep":
            try: 
                optic_disc_mask = self.deep_segmentation(ctx)
                x_min, y_min, x_max, y_max = process_masks.mask_to_bbox(optic_disc_mask)
                center = ((x_min + x_max) // 2, (y_min + y_max) // 2)
                width = x_max - x_min
                height = y_max - y_min
            except Exception as e:
                self.logger.error(f"    - Error occurred during deep optic disc segmentation: {e}. Falling back to mask generation from detected center and diameter.")
                try:
                    center, width, height = self.deep_detection(ctx)
                    optic_disc_mask = process_masks.bbox_to_mask(center, width, height, M0_shape)
                except Exception as e:
                    self.logger.error(f"    - Error occurred during deep optic disc detection: {e}.")
                    center, width, height, optic_disc_mask = None, None, None, np.zeros(M0_shape, dtype=bool)

        if optic_disc_detection_method == "moment1":
            center, width, height = self.moment1_detection(ctx)
            optic_disc_mask = process_masks.bbox_to_mask(center, width, height, M0_shape)
        
        if optic_disc_detection_method not in ["deep", "moment1"]:
            center, width, height = self.return_image_center(ctx)  # Fallback to image center if no model is used
            optic_disc_mask = process_masks.bbox_to_mask(center, width, height, M0_shape)

        ctx.output_manager.output(self.name, "optic_disc_mask", optic_disc_mask, "mask")

        ctx.set("optic_disc_mask", optic_disc_mask)
        ctx.set("optic_disc_center", center)
        ctx.set("optic_disc_width", width)
        ctx.set("optic_disc_height", height)

