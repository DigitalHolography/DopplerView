import numpy as np
from sklearn.cluster import KMeans
from dopplerview.cardiac.templates import compute_z
from dopplerview.cardiac.templates import get_cycle_template
from dopplerview.cardiac.beats import get_nb_of_positive_peaks
from dopplerview.cardiac.templates import check_validity
from dopplerview.cardiac.templates import compute_period
from dopplerview.cardiac.beats import select_regular_peaks


def compute_pre_masks_by_systolic_gradient(signals, labeled_vessels, sampling_frequency):
    """
    Compute a preliminary artery mask based on pulse analysis of the video frames within the vessel mask.
    """

    idx0 = compute_period(signals, sampling_frequency)
    s_idx, _ = select_regular_peaks(signals, "minmax", idx0)

    is_pure = np.array([check_validity(sig, sampling_frequency) for sig in signals])
    if not is_pure.any():
        is_pure[:] = True

    # Step 4: Combine into artery / vein masks
    branch_ids = np.unique(labeled_vessels)
    branch_ids = branch_ids[branch_ids > 0]
    if branch_ids.size != len(signals):
        raise ValueError("signals must contain exactly one row per labeled vessel branch")
    valid_arteries = branch_ids[is_pure & (s_idx == 1)]
    valid_veins = branch_ids[is_pure & (s_idx != 1)]
    pre_mask_artery = np.isin(labeled_vessels, valid_arteries)
    pre_mask_vein = np.isin(labeled_vessels, valid_veins)

    return pre_mask_artery, pre_mask_vein


def compute_pre_masks_by_clustering(signals, labeled_vessels, sampling_frequency):
    """
    Compute a preliminary artery mask based on the clustering of the complex first Fourier harmonic of all signals. 
    The 2 clusters are then classified as artery or vein based on the number of positive peaks in their median signal's gradient.
    """

    # --- Compute median heartbeat template for each branch ---
    cycle_templates = [get_cycle_template(branch, sampling_frequency, return_period=True) for branch in signals]
    templates, periods = zip(*cycle_templates)
    z = np.array([compute_z(template) for template in templates])
    X = np.column_stack([
        np.real(z),
        np.imag(z)
    ])

    # --- Cluster branches based on heartbeat template shape ---
    labels = KMeans(
        n_clusters=2,
        random_state=0
    ).fit_predict(X)

    branch_ids = np.unique(labeled_vessels)
    branch_ids = branch_ids[branch_ids > 0]
    if branch_ids.size != len(signals):
        raise ValueError("signals must contain exactly one row per labeled vessel branch")

    cluster0 = np.where(labels == 0)[0]
    cluster1 = np.where(labels == 1)[0]

    mask0 = np.isin(labeled_vessels, branch_ids[cluster0])
    mask1 = ~mask0 & (labeled_vessels > 0)

    cluster0_period = np.median(np.array(periods)[cluster0], axis=0)
    cluster1_period = np.median(np.array(periods)[cluster1], axis=0)

    cluster0_signal = np.median(signals[cluster0], axis=0)
    cluster1_signal = np.median(signals[cluster1], axis=0)

    # --- Classify based on number of positive peaks in the gradient of the median heartbeat ---
    cluster0_peaks = get_nb_of_positive_peaks(cluster0_signal, cluster0_period)
    cluster1_peaks = get_nb_of_positive_peaks(cluster1_signal, cluster1_period)

    if cluster0_peaks > cluster1_peaks:
        mask_artery = mask0
        mask_vein = mask1
        labels = np.where(labels == 0, 0, 1)  # artery=0, vein=1
    else:
        mask_artery = mask1
        mask_vein = mask0
        labels = np.where(labels == 0, 1, 0)  # artery=1, vein=0

    return mask_artery, mask_vein, labels, z


# ================================ Correlation ============================================== #
