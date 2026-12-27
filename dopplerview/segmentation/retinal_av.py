"""Interpret retinal model predictions as artery and vein masks."""

import numpy as np


def split_prediction(mask, activation):
    if activation == "argmax":
        # Label 3 belongs to both masks.
        return np.where((mask == 1) | (mask == 3), 1, 0), np.where((mask == 2) | (mask == 3), 1, 0)
    return mask[0], mask[1]
