import json
import logging
import math
from pathlib import Path
import re

import h5py

logger = logging.getLogger(__name__)

def h5_group_to_dict(group, string_dtype=True):
    result = {}
    for key, item in group.items():
        if isinstance(item, h5py.Dataset):
            result[key] = item[()].decode() if string_dtype and isinstance(item[()], bytes) else item[()]
        elif isinstance(item, h5py.Group):
            result[key] = h5_group_to_dict(item, string_dtype=string_dtype)
    return result

def read_h5_to_dict(h5_path):
    """Reads an .h5 file and returns its contents as a dictionary."""
    cache = {}
    metadata = {}
    with h5py.File(h5_path, "r") as h5:
        for key in h5.keys():
            if key == "metadata":
                metadata = h5_group_to_dict(h5[key])
            else:
                cache[key] = h5[key][()]
    return cache, metadata

def hdf5_safe(x):
    if isinstance(x, Path):
        return str(x)
    return x

def write_dict_to_h5(data_dict, h5_path, overwrite=True):
    with h5py.File(h5_path, "a") as h5_cache:
        for key, value in data_dict.items():
            if key in h5_cache:
                if overwrite:
                    del h5_cache[key]
                else:
                    continue
            try:
                h5_cache.create_dataset(key, data=hdf5_safe(value))
            except Exception as e:
                logger.error(f"Failed to write key '{key}' to HDF5 file: {e}")

# Earlier HD files sometimes omit the band index. Only actual band names
# match, so projections, ratios and auxiliary datasets never become videos.
_BOUND = r"[0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?"
_BAND_NAME = re.compile(rf"band_(?:[0-9]+_)?({_BOUND})_({_BOUND})")


def _band_bounds(name):
    match = _BAND_NAME.fullmatch(name)
    if match is None:
        raise ValueError(f"Invalid HD frequency-band path {name!r}.")
    low, high = map(float, match.groups())
    if not (0 <= low < high < math.inf):
        raise ValueError(f"Invalid HD frequency bounds in {name!r}.")
    return low, high


def read_hd_parameters(h5):
    """Read the selected recording's embedded settings without loading videos."""
    if "HD_parameters" not in h5:
        return {}
    try:
        parameters = json.loads(h5["HD_parameters"][()])
    except (ValueError, TypeError) as exc:
        raise ValueError("HD_parameters must contain a JSON object.") from exc
    if not isinstance(parameters, dict):
        raise ValueError("HD_parameters must contain a JSON object.")
    return parameters


def _band_paths(h5, generic_band_names):
    parameters = read_hd_parameters(h5)
    if "band_roles" in parameters:
        roles = parameters["band_roles"]
        if not isinstance(roles, dict) or not all(
            isinstance(roles.get(key), str) for key in ("low", "high")
        ):
            raise ValueError("HD_parameters.band_roles must name both low and high datasets.")
        low, high = roles["low"], roles["high"]
        if _band_bounds(low) >= _band_bounds(high):
            raise ValueError("HD_parameters.band_roles must specify distinct, ordered ranges.")
        return low, high

    if any(name in h5 for name in generic_band_names):
        # Never combine one generic band with a guessed frequency range.
        return generic_band_names

    videos = []
    legacy_videos = []
    wrong_rank = None
    for name in h5:
        if not _BAND_NAME.fullmatch(name):
            continue
        band = h5[name]
        if not isinstance(band, h5py.Dataset):
            continue
        if band.ndim != 3:
            wrong_rank = name
            continue
        # Do not let an unindexed legacy dataset change the selected pair.
        candidates = videos if name.count("_") == 3 else legacy_videos
        candidates.append((_band_bounds(name), name))
    videos = videos or legacy_videos
    if len(videos) < 2:
        if wrong_rank is not None:
            raise ValueError(f"HD /{wrong_rank} is not a 3-D frequency-band video.")
        return ()
    videos.sort()
    if videos[0][0] == videos[1][0] or videos[-1][0] == videos[-2][0]:
        raise ValueError("Ambiguous HD frequency-band extrema require explicit band_roles.")
    return videos[0][1], videos[-1][1]


def read_bands(h5, generic_band_names=("LF_M0", "HF_M0"), *, expected_shape=None):
    """Read only the selected low/high videos, or return [] for an absent pair."""
    paths = _band_paths(h5, generic_band_names)
    if not paths or any(name not in h5 for name in paths):
        logger.warning("No complete HD low/high pair exported. Skipping band analysis.")
        return []
    for name in paths:
        band = h5[name]
        if (not isinstance(band, h5py.Dataset) or band.ndim != 3
                or band.dtype.kind not in "iuf" or not all(band.shape)):
            raise ValueError(f"HD /{name} must be a nonempty real 3-D frequency-band video.")
        if expected_shape is None:
            expected_shape = band.shape
        if band.shape != expected_shape:
            raise ValueError(f"HD /{name} shape {band.shape} must match (frame, y, x) {expected_shape}.")
    return [(name, h5[name][()]) for name in paths]
