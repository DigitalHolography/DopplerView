import numpy as np
from skimage.restoration import inpaint


def inpaint_frame(frame, mask):
    """
    Inpaint a single frame using biharmonic inpainting.

    Parameters
    ----------
    frame : ndarray
        2D array representing the image to be inpainted.
    mask : ndarray
        2D boolean array where True indicates the pixels to be inpainted.

    Returns
    -------
    inpainted_frame : ndarray
        The inpainted image.
    """

    # Ensure the frame is in float format for inpainting
    frame_float = frame.astype(np.float32)

    # Inpaint the frame using the provided mask
    inpainted_frame = inpaint.inpaint_biharmonic(frame_float, mask)

    return inpainted_frame

def inpaint_stack(stack, mask, executor=None, dilation_radius=0):
    """
    Inpaint a stack of frames using biharmonic inpainting.

    Parameters
    ----------
    stack : ndarray
        3D array representing the stack of images to be inpainted (T, H, W).
    mask : ndarray
        2D boolean array where True indicates the pixels to be inpainted.
    executor : SharedExecutor, optional
        Central pipeline executor. Without it, frames run sequentially.
    dilation_radius : int
        Radius for dilating the mask before inpainting.

    Returns
    -------
    inpainted_stack : ndarray
        The inpainted stack of images.
    """

    if dilation_radius > 0:
        from skimage.morphology import dilation, disk
        mask = dilation(mask, disk(dilation_radius))
        
    def _inpaint_frame(frame):
        return inpaint_frame(frame, mask)

    if executor is None:
        inpainted_stack = np.array([_inpaint_frame(frame) for frame in stack])
    else:
        inpainted_stack = executor.map(
            _inpaint_frame,
            stack,
            task_name="stack inpainting",
        )

    return inpainted_stack
