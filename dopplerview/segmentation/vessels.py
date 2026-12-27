import numpy as np
from skimage.filters import frangi
from skimage.morphology import closing
from skimage.morphology import skeletonize
from skimage.morphology import disk
from skimage.measure import label
from skimage.segmentation import watershed
from skimage.segmentation import find_boundaries
from scipy.ndimage import distance_transform_edt
from scipy.ndimage import binary_dilation
from scipy.ndimage import convolve
from dopplerview.processing.spatial.geometry import disk_mask
from dopplerview.processing.spatial.components import bwareafilt_largest


def frangi_mask(image):
    return ~frangi(image).astype(bool)


def get_labeled_vessels(mask, mask_optic_disc=True, x_center=None, y_center=None, r1=0.1, r2=0.35):
    numX, numY = mask.shape

    if mask_optic_disc:
        if x_center is None:
            x_center = numY / 2
        if y_center is None:
            y_center = numX / 2

    # Skeletonize and remove central circle
    skel = skeletonize(mask)
    if mask_optic_disc:
        circle_mask = disk_mask(numX, numY, R1=r1, center=(x_center / numY, y_center/ numX))
        skel = skel & ~circle_mask

    # Remove branch points
    neigh = np.array([[1,1,1],[1,10,1],[1,1,1]])
    bp_map = convolve(skel.astype(int), neigh, mode='constant') >= 13  # heuristic
    skel_no_branches = skel & ~binary_dilation(bp_map, disk(2))

    # Label branches
    label_skel = label(skel_no_branches)
    n = label_skel.max()

    # Distance transform (negative for watershed)
    D = -distance_transform_edt(mask)
    D[~(mask)] = -np.inf

    # Markers from skeleton
    markers = label_skel > 0
    markers = binary_dilation(markers, disk(1))

    # Watershed
    L = watershed(~markers)
    edges = find_boundaries(L, mode='outer')
        
    L[edges] = 0
    # L[L>1] = 1

    L = L * mask

    labeled_vessels = np.zeros_like(mask, dtype=int)
    for i in range(1, n + 1):
        branch_pixels = (L == i)
        labeled_vessels[branch_pixels] = i
    
    if mask_optic_disc:
        labeled_vessels *= ~circle_mask

    return labeled_vessels, edges


def clean_vessel_mask(
    raw_mask,
    image_shape,
    optic_disc_center=None,
    diaphragm_radius=None,
    connect_radius=None,
    tolerance=0,
):
    """
    Clean vessel mask by:
      1. Optionally reconnecting vessels through the optic disc.
      2. Optionally bridging small gaps (tolerance).
      3. Keeping only the largest connected component.
      4. Optionally restricting to the diaphragm mask.

    Parameters
    ----------
    raw_mask : ndarray[bool]
        Input vessel mask.
    image_shape : tuple[int, int]
        (height, width).
    optic_disc_center : tuple[int, int], optional
        Center of the optic disc.
    diaphragm_radius : int, optional
        Radius of the diaphragm mask.
    connect_radius : int, optional
        Radius added temporarily for connectivity analysis.
        Defaults to crop_radius if not provided.
    tolerance : int, default=0
        Radius (pixels) used for binary closing before
        connected-component analysis.
    """
    height, width = image_shape

    if optic_disc_center is None:
        optic_disc_center = (width // 2, height // 2)

    connect_mask = None

    connect_mask = disk_mask(
        height,
        width,
        R1=connect_radius,
        center=optic_disc_center,
    )

    mask_for_cc = raw_mask.copy()

    if connect_mask is not None:
        mask_for_cc |= connect_mask

    if tolerance > 0:
        mask_for_cc = closing(
            mask_for_cc,
            footprint=disk(tolerance),
        )

    # Largest connected component
    largest_component = bwareafilt_largest(
        mask_for_cc,
        connectivity=2,
    )

    # Keep only original vessel pixels
    clean = raw_mask & largest_component

    # Apply diaphragm mask
    if diaphragm_radius is not None:
        diaphragm_mask = disk_mask(
            height,
            width,
            R1=diaphragm_radius,
        )

        clean &= diaphragm_mask

    # Reconnect vessels through optic disc
    if connect_mask is not None:
        clean = clean & ~connect_mask | (raw_mask & connect_mask)
    return clean


def remove_small_vessels(labeled_vessels, min_size=10):
    unique_labels, counts = np.unique(labeled_vessels, return_counts=True)
    small_labels = unique_labels[counts < min_size]
    if small_labels.size:
        labeled_vessels[np.isin(labeled_vessels, small_labels)] = 0
    return labeled_vessels
