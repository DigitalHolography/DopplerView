import numpy as np
from skimage.measure import label
from skimage.measure import regionprops
from functools import partial
from dopplerview.processing.spatial.geometry import draw_connection
from dopplerview.processing.spatial.geometry import get_all_points_in_radius


def bwareafilt_largest(binary_mask, connectivity=2):
    """
    Equivalent to MATLAB: bwareafilt(binary_mask, 1, 8)

    connectivity:
        1 → 4-connectivity
        2 → 8-connectivity (MATLAB 8)
    """
    labeled = label(binary_mask, connectivity=connectivity)
    
    if labeled.max() == 0:
        return np.zeros_like(binary_mask, dtype=bool)

    # Count pixels per label
    counts = np.bincount(labeled.ravel())
    counts[0] = 0  # ignore background

    largest_label = counts.argmax()
    return labeled == largest_label


def connect_components(mask, max_distance=5, executor=None):
    """
    Connect components in a binary mask that are within a certain distance of each other.

    Parameters:
    - mask: 2D numpy array (binary mask)
    - max_distance: Maximum distance to connect components

    Returns:
    - connected_mask: 2D numpy array (binary mask) with connected components
    """
    labeled_mask = label(mask)
    props = regionprops(labeled_mask)
    if not props:
        # Reducing an empty list of components would return scalar False.
        return np.zeros_like(mask, dtype=bool)

    # Create a distance map
    # distance_map = distance_transform_edt(~mask)

    mask_cpy = mask.copy()

    def connect_neighbours(prop, mask, labeled_mask, max_distance):
        # Get the coordinates of the current component
        coords = prop.coords

        # Check if any pixel in the component is within max_distance of another component
        for coord in coords:
            neighbourhood = get_all_points_in_radius((labeled_mask != 0) & (labeled_mask != prop.label), (coord[1], coord[0]), max_distance)
            for neighbour in neighbourhood:
                # if not mask[neighbour[1], neighbour[0]]:
                #     # Draw a line between the two points
                    mask = draw_connection(mask, (coord[1], coord[0]), (neighbour[0], neighbour[1]), thickness=2)

        return mask
    
    f = partial(connect_neighbours, mask=mask_cpy, labeled_mask=labeled_mask, max_distance=max_distance)
    if executor is None:
        masks = np.stack([f(prop) for prop in props], axis=0)
    else:
        masks = executor.map(
            f,
            props,
            chunking=False,
            task_name="component connection",
        )

    return np.logical_or.reduce(masks)


def keep_connected_components(mask, anchor, negative=False):
    """
    Keep only the connected components in the mask that are connected to the anchor.

    Parameters:
    - mask: 2D numpy array (binary mask)
    - anchor: 2D numpy array (binary mask) indicating the anchor points

    Returns:
    - cleaned_mask: 2D numpy array (binary mask) with only the connected components
      that are connected to the anchor.
    """
    labeled_mask = label(mask)
    anchor_labels = np.unique(labeled_mask[anchor > 0])
    
    negative_mask = np.isin(labeled_mask, anchor_labels) if negative else ~np.isin(labeled_mask, anchor_labels)
    
    cleaned_mask = mask & ~negative_mask

    return cleaned_mask
