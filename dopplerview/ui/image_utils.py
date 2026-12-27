import cv2
import numpy as np
from PIL import Image, ImageTk


def np_to_tk(img: np.ndarray):
    """Convert numpy image to Tkinter-compatible PhotoImage."""
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)

    img = img.astype(np.uint8)
    pil_img = Image.fromarray(img)
    return ImageTk.PhotoImage(pil_img)


def resize_preview_to_fit(img: np.ndarray, max_width: int, max_height: int, *, upscale=False) -> np.ndarray:
    """Fit the full image inside the preview area, preserving its aspect ratio."""
    img = np.asarray(img)
    height, width = img.shape[:2]
    max_width = max(1, int(max_width))
    max_height = max(1, int(max_height))

    scale = min(max_width / width, max_height / height)
    if scale == 1.0 or (scale > 1 and not upscale):
        return img.astype(np.uint8, copy=False)

    new_size = (
        max(1, min(max_width, int(width * scale))),
        max(1, min(max_height, int(height * scale))),
    )
    interpolation = cv2.INTER_LINEAR if scale > 1 else cv2.INTER_AREA
    return cv2.resize(img, new_size, interpolation=interpolation).astype(
        np.uint8,
        copy=False,
    )




def overlay_preview(image, optic_disc_mask=None, artery_mask=None, vein_mask=None, choroidal_artery_mask=None, choroidal_vein_mask=None, choroidal_aliased_artery_mask=None):
    """Build a lightweight RGB preview image inside the worker process."""
    if image is None:
        return None

    img = np.asarray(image).copy()
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)

    if optic_disc_mask is not None:
        img[np.asarray(optic_disc_mask) > 0] = [255, 255, 255]

    if artery_mask is not None:
        if vein_mask is not None:
            img[np.asarray(artery_mask) > 0] = [255, 0, 0]
        else:
            img[np.asarray(artery_mask) > 0] = [255, 250, 250]

    if vein_mask is not None:
        img[np.asarray(vein_mask) > 0] = [0, 0, 255]

    if choroidal_artery_mask is not None:
            img[choroidal_artery_mask > 0] = [255, 127, 0]

    if choroidal_vein_mask is not None:
            img[choroidal_vein_mask > 0] = [0, 255, 255]

    if choroidal_aliased_artery_mask is not None:
            img[choroidal_aliased_artery_mask > 0] = [0, 255, 0]

    return img.astype(np.uint8, copy=False)


def resize_preview_for_queue(img, max_side=900):
    """Avoid sending very large arrays through multiprocessing.Queue."""
    if img is None:
        return None

    img = np.asarray(img)
    h, w = img.shape[:2]
    largest = max(h, w)
    if largest <= max_side:
        return img.astype(np.uint8, copy=False)

    scale = max_side / largest
    new_size = (max(1, int(w * scale)), max(1, int(h * scale)))
    return cv2.resize(img, new_size, interpolation=cv2.INTER_AREA).astype(np.uint8, copy=False)


def build_step_preview(pipeline):
    """Extract the same previews as the Tk app, but from the child pipeline context."""
    ctx = pipeline.ctx

    img = ctx.get("M0_ff_image")
    optic_disc_mask = ctx.get("optic_disc_mask")
    art = ctx.get("retinal_artery_mask")
    if art is None:
        art = ctx.get("retinal_vessel_mask")
    vein = ctx.get("retinal_vein_mask")
    chorr_art = ctx.get("choroidal_artery_mask")
    chorr_vein = ctx.get("choroidal_vein_mask")
    chorr_aliased = ctx.get("choroidal_aliased_artery_mask")
    return resize_preview_for_queue(overlay_preview(img, optic_disc_mask, art, vein, chorr_art, chorr_vein, chorr_aliased))
