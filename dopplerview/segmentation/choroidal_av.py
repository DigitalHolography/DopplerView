"""Choroidal artery, vein and aliased artery classification."""

import numpy as np
from skimage.measure import label
from skimage.morphology import dilation, disk, opening

from dopplerview.processing.spatial import components
from dopplerview.segmentation import cluster_signals, vessels


def segment_by_clustering(vessel_mask, center, video, high, low, frequency, period, retinal):
    # Get artery and vein masks based on clustering of the choroidal vessel signals.
    # We begin by clustering the signals using their fourier features, allowing to identify arteries.
    # Compare both frequency bands to distinguish veins from aliased arteries.
    for name, band in (("HF", high), ("LF", low)):
        if band is None or band.shape != video.shape or not np.isfinite(band).any():
            raise ValueError(f"Choroidal clustering requires a usable {name} band matching M0")

    labels = None
    if center is not None:
        labels, _ = vessels.get_labeled_vessels(vessel_mask, x_center=center[0], y_center=center[1])
    if labels is None or np.unique(labels[labels > 0]).size < 2:
        labels, _ = vessels.get_labeled_vessels(vessel_mask, mask_optic_disc=False)

    arteries, candidates = cluster_signals.split_arteries(video, labels, frequency, period)
    aliased, veins = cluster_signals.split_veins(candidates, retinal, high, low)
    return arteries, veins, aliased


def segment_by_threshold(corr_M0, corr_HF, retinal_artery_mask, retinal_vein_mask, executor, logger):
    retinal_vessel_mask = dilation(retinal_artery_mask | retinal_vein_mask)

    logger.info("    - Identifying choroidal aliased arteries with -0.2 correlation threshold in high frequency signal and -0.25 for M0 correlation.")
    pre_aliased_arteries = corr_HF < -0.2   # Identify aliased arteries based on high frequency correlation
    connected_arteries = components.connect_components(
        pre_aliased_arteries,
        max_distance=5,
        executor=executor,
    )  # Connect disconnected aliased arteries that are close to each other
    large_arteries = opening(connected_arteries, disk(2))
    anti_correlated_vessels = corr_M0 < -0.25
    aliased_arteries = components.keep_connected_components(anti_correlated_vessels, large_arteries) # Keep only the vessels that are connected to the aliased arteries
    choroidal_aliased_artery_mask = aliased_arteries & ~retinal_vessel_mask  # Remove retinal vessels

    logger.info("    - Identifying choroidal veins with -0.15 correlation threshold in M0 signal.")
    pre_veins = corr_M0 < -0.15
    veins = components.keep_connected_components(pre_veins, aliased_arteries, negative=True)   # Remove aliased arteries from the vein mask
    veins = vessels.remove_small_vessels(label(veins), min_size=10) > 0
    choroidal_vein_mask = veins & ~retinal_vessel_mask  # Remove retinal vessels

    logger.info("    - Identifying choroidal arteries with 0.12 correlation threshold in M0 signal.")
    arteries = corr_M0 > 0.12
    arteries = vessels.remove_small_vessels(label(arteries), min_size=10) > 0
    choroidal_artery_mask = arteries & ~retinal_vessel_mask  # Remove retinal vessels

    return choroidal_artery_mask, choroidal_vein_mask, choroidal_aliased_artery_mask
