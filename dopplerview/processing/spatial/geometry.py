import numpy as np


def disk_mask(numX, numY, R1, center=(0.5, 0.5), R2=None):
    """
    Creates a binary disk-shaped mask on a normalized grid.

    Parameters:
        numX (int): number of rows (height)
        numY (int): number of columns (width)
        R1 (float): inner radius
        R2 (float): outer radius (default 2)
        center (tuple): center of the disk in normalized coordinates (default (0.5, 0.5))

    Returns:
        mask (np.ndarray): binary mask of shape (numX, numY)
    """
    if R2 is not None and R1 > R2:
        raise ValueError("R1 must be less than or equal to R2")

    y_center, x_center = center

    # normalized grid from 0 to 1
    x = np.linspace(0, 1, numX)
    y = np.linspace(0, 1, numY)
    Y, X = np.meshgrid(y, x)  # X = cols, Y = rows (MATLAB style)

    R = (X - x_center) ** 2 + (Y - y_center) ** 2

    if R2 is None:
        mask = R <= R1**2
    else:
        mask = (R > R1**2) & (R <= R2**2)

    return mask.astype(bool)


def elliptical_mask(ny, nx, radius_frac, center = None):
    radius_frac = max(0.0, min(1.0, float(radius_frac)))
    a = (nx / 2) * radius_frac
    b = (ny / 2) * radius_frac

    Y, X = np.ogrid[:ny, :nx]

    if center is None:
        cy, cx = ny / 2, nx / 2
    else:
        cy, cx = center

    mask = ((X - cx) / a) ** 2 + ((Y - cy) / b) ** 2 <= 1.0
    return mask


def mask_to_bbox(mask):
    """
    Compute bounding box from a binary mask.

    Parameters
    ----------
    mask : np.ndarray
        Binary mask of shape (H, W)

    Returns
    -------
    x_min, y_min, x_max, y_max : int
        Bounding box coordinates

    Returns None if mask is empty.
    """

    ys, xs = np.where(mask)

    if len(xs) == 0 or len(ys) == 0:
        return None

    x_min = xs.min()
    x_max = xs.max()

    y_min = ys.min()
    y_max = ys.max()

    return x_min, y_min, x_max, y_max


def bbox_to_mask(center, width, height, target_shape):
        x_center, y_center = center

        h, w = target_shape

        # Coordinate grid
        X, Y = np.meshgrid(
            np.arange(1, w + 1),
            np.arange(1, h + 1)
        )

        # Ellipse radii
        rx = width / 2
        ry = height / 2

        if rx > 0 and ry > 0:

            norm_dist = (
                ((X - x_center) ** 2) / (rx ** 2)
                + ((Y - y_center) ** 2) / (ry ** 2)
            )

            optic_disk_mask = norm_dist <= 1

        else:
            optic_disk_mask = np.zeros((h, w), dtype=bool)

        return optic_disk_mask


def draw_connection(mask, point1, point2, thickness=1):
    """
    Draw a line connecting two points in a binary mask.

    Parameters:
    - mask: 2D numpy array (binary mask)
    - point1: Tuple (x1, y1) for the first point
    - point2: Tuple (x2, y2) for the second point
    - thickness: Thickness of the line

    Returns:
    - mask_with_line: 2D numpy array with the line drawn
    """
    from skimage.draw import line

    rr, cc = line(point1[1], point1[0], point2[1], point2[0])
    
    # Ensure the coordinates are within the mask bounds
    rr = np.clip(rr, 0, mask.shape[0] - 1)
    cc = np.clip(cc, 0, mask.shape[1] - 1)

    mask_with_line = mask.copy()
    
    for t in range(-thickness // 2, thickness // 2 + 1):
        rr_offset = np.clip(rr + t, 0, mask.shape[0] - 1)
        cc_offset = np.clip(cc + t, 0, mask.shape[1] - 1)
        mask_with_line[rr_offset, cc_offset] = True

    return mask_with_line



def get_all_points_in_radius(mask, center, radius):
    """
    Get all points in the mask that are within a given radius from a center point.

    Parameters:
    - mask: 2D numpy array (binary mask)
    - center: Tuple (x, y) for the center point
    - radius: Radius in pixels

    Returns:
    - points_in_radius: List of tuples (x, y) of points within the radius
    """
    y_indices, x_indices = np.where(mask)
    points_in_radius = []
    
    for x, y in zip(x_indices, y_indices):
        if np.sqrt((x - center[0])**2 + (y - center[1])**2) <= radius:
            points_in_radius.append((x, y))
    
    return points_in_radius
