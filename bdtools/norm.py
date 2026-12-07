#%% Imports -------------------------------------------------------------------

import warnings
import numpy as np

#%% Helpers -------------------------------------------------------------------

def _check_sample_fraction(sample_fraction):
    if not 0 < sample_fraction <= 1:
        raise ValueError("sample_fraction should be a float in (0, 1]")

def _sample_values(img, msk, sample_fraction, rng):

    """ Return the non-NaN values of img (restricted to msk, randomly
    subsampled to sample_fraction) used to compute normalization stats. """

    val = img[msk] if msk is not None else img.ravel()
    val = val[~np.isnan(val)]
    if sample_fraction < 1 and val.size > 0:
        keep = rng.random(val.size) < sample_fraction
        if keep.any():
            val = val[keep]
    return val

def _normalize_array(
        arr, mask, is3D, isRGB, sample_fraction, rng, norm_func):

    """ Normalize one ndarray image by image, in a float32 copy. The last 2
    (is3D=False) or 3 (is3D=True) spatial axes, plus a trailing RGB axis if
    isRGB=True, form one image. Leading axes (if any) index images in a
    stack. norm_func(img, val) normalizes img in place. """

    if not isinstance(arr, np.ndarray):
        raise TypeError("arr must be np.ndarray or list of np.ndarray")
    img_ndim = (3 if is3D else 2) + (1 if isRGB else 0)
    if arr.ndim < img_ndim:
        raise ValueError(
            f"is3D={is3D}, isRGB={isRGB} expects arrays with >= {img_ndim} "
            f"dims, got shape {arr.shape}"
            )
    if isRGB and arr.shape[-1] != 3:
        raise ValueError(
            "isRGB=True expects channels on the last axis (size 3), "
            f"got shape {arr.shape}"
            )
    if mask is not None:
        mask = np.asarray(mask)
        if mask.dtype != bool:
            raise TypeError("mask should be a boolean array")
        # RGB: a spatial mask (without channel axis) applies to all channels
        if isRGB and mask.shape == arr.shape[:-1]:
            mask = np.broadcast_to(mask[..., None], arr.shape)
        if mask.shape != arr.shape:
            raise ValueError(
                f"array and mask should have the same shape, "
                f"got {arr.shape} and {mask.shape}"
                )

    # C-ordered float32 copy, so reshape below returns a view
    out = np.array(arr, dtype=np.float32, order="C", copy=True)
    img_shape = out.shape[-img_ndim:]
    imgs = out.reshape(-1, *img_shape)
    msks = None if mask is None else mask.reshape(-1, *img_shape)

    for i in range(imgs.shape[0]):
        val = _sample_values(
            imgs[i], None if msks is None else msks[i], sample_fraction, rng)
        if val.size == 0:
            warnings.warn(
                f"image {i}: no valid (non-NaN, unmasked) values, "
                "set to NaN", RuntimeWarning, stacklevel=3)
            imgs[i] = np.nan
            continue
        norm_func(imgs[i], val)

    return out

def _normalize(arr, mask, is3D, isRGB, sample_fraction, seed, norm_func):

    _check_sample_fraction(sample_fraction)
    rng = np.random.default_rng(seed)

    if isinstance(arr, np.ndarray):
        return _normalize_array(
            arr, mask, is3D, isRGB, sample_fraction, rng, norm_func)

    if isinstance(arr, (list, tuple)):
        if mask is None:
            mask = [None] * len(arr)
        elif not isinstance(mask, (list, tuple)) or len(mask) != len(arr):
            raise ValueError(
                "mask should be a list with the same length as arr")
        return [
            _normalize_array(
                ar, msk, is3D, isRGB, sample_fraction, rng, norm_func)
            for ar, msk in zip(arr, mask)
            ]

    raise TypeError("arr must be np.ndarray or list of np.ndarray")

#%% Function: norm_gcn() ------------------------------------------------------

def norm_gcn(
        arr, is3D=False, isRGB=False, sample_fraction=1, mask=None, seed=None):

    """
    Global contrast normalization.

    Each image is normalized by subtracting its mean and dividing by its
    standard deviation. Calculation can be restricted to a random fraction
    (sample_fraction) and/or a given selection (mask). NaNs are ignored.

    Images are defined by is3D:
        - is3D=False : the last 2 axes form one image, so a 3D array is
          treated as a stack of 2D images, each normalized independently.
        - is3D=True : the last 3 axes form one image, so a 3D array is a
          single volume and a 4D array a stack of volumes.
    If isRGB=True, a trailing channel axis (size 3) is added to each image
    and the 3 channels are normalized together (preserves colour balance):

        is3D   isRGB   image          stack
        False  False   (Y, X)         (N, Y, X)
        False  True    (Y, X, 3)      (N, Y, X, 3)
        True   False   (Z, Y, X)      (N, Z, Y, X)
        True   True    (Z, Y, X, 3)   (N, Z, Y, X, 3)

    Each element of a list is processed the same way.

    Parameters
    ----------
    arr : ndarray or list of ndarrays (uint8, uint16 or float)
        Array(s) to be normalized.

    is3D : bool
        Whether images are 3D volumes (True) or 2D images (False).

    isRGB : bool
        Whether images have a trailing RGB channel axis (size 3).

    sample_fraction : float
        Fraction of each image considered for mean and standard deviation
        calculation. Must be in (0, 1].

    mask : ndarray or list of ndarrays (bool)
        Selection of the array(s) considered for mean and standard deviation
        calculation. Mask(s) and array(s) must be of the same shape. With
        isRGB=True, a mask without the channel axis is applied to all 3
        channels.

    seed : int or None
        Seed of the random generator used for sampling (reproducibility).

    Returns
    -------
    arr : ndarray or list of ndarrays (float32)
        Normalized array(s). Constant images are returned as zeros.

    """

    def _gcn(img, val):
        mean = val.mean(dtype=np.float64)
        std = val.std(dtype=np.float64)
        img -= mean
        if std > 0:
            img /= std

    return _normalize(arr, mask, is3D, isRGB, sample_fraction, seed, _gcn)

#%% Function: norm_pct() ------------------------------------------------------

def norm_pct(
        arr,
        is3D=False,
        isRGB=False,
        pct_low=0.01,
        pct_high=99.99,
        sample_fraction=1,
        mask=None,
        seed=None,
        ):

    """
    Percentile normalization.

    Each image is normalized from 0 to 1 considering a range determined by
    a low and a high percentile value (pct_low and pct_high). Out of range
    values are clipped and NaNs are ignored. Calculation can be restricted to
    a random fraction (sample_fraction) and/or a given selection (mask).

    Images are defined by is3D:
        - is3D=False : the last 2 axes form one image, so a 3D array is
          treated as a stack of 2D images, each normalized independently.
        - is3D=True : the last 3 axes form one image, so a 3D array is a
          single volume and a 4D array a stack of volumes.
    If isRGB=True, a trailing channel axis (size 3) is added to each image
    and the 3 channels are normalized together (preserves colour balance):

        is3D   isRGB   image          stack
        False  False   (Y, X)         (N, Y, X)
        False  True    (Y, X, 3)      (N, Y, X, 3)
        True   False   (Z, Y, X)      (N, Z, Y, X)
        True   True    (Z, Y, X, 3)   (N, Z, Y, X, 3)

    Each element of a list is processed the same way.

    Parameters
    ----------
    arr : ndarray or list of ndarrays (uint8, uint16 or float)
        Array(s) to be normalized.

    is3D : bool
        Whether images are 3D volumes (True) or 2D images (False).

    isRGB : bool
        Whether images have a trailing RGB channel axis (size 3).

    pct_low : float
        Percentile to determine the low value of the normalization range.
        Must be >= 0 and < pct_high. 0 gives the minimum value.

    pct_high : float
        Percentile to determine the high value of the normalization range.
        Must be > pct_low and <= 100. 100 gives the maximum value.

    sample_fraction : float
        Fraction of each image considered for percentile calculation.
        Must be in (0, 1].

    mask : ndarray or list of ndarrays (bool)
        Selection of the array(s) considered for percentile calculation.
        Mask(s) and array(s) must be of the same shape. With isRGB=True,
        a mask without the channel axis is applied to all 3 channels.

    seed : int or None
        Seed of the random generator used for sampling (reproducibility).

    Returns
    -------
    arr : ndarray or list of ndarrays (float32)
        Normalized array(s). Constant images are returned as zeros.

    """

    if not 0 <= pct_low < pct_high <= 100:
        raise ValueError("percentiles should satisfy 0 <= pct_low < pct_high <= 100")

    def _pct(img, val):
        low, high = np.percentile(val, [pct_low, pct_high])
        np.clip(img, low, high, out=img)
        img -= low
        if high > low:
            img /= (high - low)

    return _normalize(arr, mask, is3D, isRGB, sample_fraction, seed, _pct)

#%% Execute -------------------------------------------------------------------

if __name__ == "__main__":

    # Imports -----------------------------------------------------------------

    import time
    import napari
    from bdtools.data.load import load_data

    # Initialize --------------------------------------------------------------

    # Paths
    dataset = "em_mito"
    # dataset = "fluo_tissue"
    # dataset = "fluo_nuclei_instance"
    # dataset = "fluo_nuclei_semantic"
    # dataset = "sat_roads"

    # Load --------------------------------------------------------------------

    X, _ = load_data(dataset=dataset, display=False)

    if isinstance(X, list):
        X = X[0]
    is3D = "em_mito" in dataset
    isRGB = "sat_roads" in dataset

    # Stats -------------------------------------------------------------------

    def _print_stats(X, output):        
        print(f"avg (raw) {np.mean(X):.3f} | (norm.) {np.mean(output):.3f}")
        print(f"std (raw) {np.std(X):.3f} | (norm.) {np.std(output):.3f}")
        print(f"min (raw) {np.min(X):.3f} | (norm.) {np.min(output):.3f}")
        print(f"max (raw) {np.max(X):.3f} | (norm.) {np.max(output):.3f}\n")

    # norm_gcn() --------------------------------------------------------------

    norm_gcn_params = {
        "is3D"            : is3D,
        "isRGB"           : isRGB,
        "sample_fraction" : 1,
        "mask"            : None,
        }

    t0 = time.time()
    print("norm_gcn() : ", end="", flush=True)
    
    output = norm_gcn(X, **norm_gcn_params)
    
    print(f"{time.time() - t0:.3f}s")
    _print_stats(X, output)

    # norm_pct() --------------------------------------------------------------

    norm_pct_params = {
        "is3D"            : is3D,
        "isRGB"           : isRGB,
        "pct_low"         : 0.01,
        "pct_high"        : 99.99,
        "sample_fraction" : 1,
        "mask"            : None,
        }

    t0 = time.time()
    print("norm_pct() : ", end="", flush=True)
    
    output = norm_pct(X, **norm_pct_params)
    
    print(f"{time.time() - t0:.3f}s")
    _print_stats(X, output)
    
    # Display -----------------------------------------------------------------

    min_int = np.min(output) 
    max_int = np.max(output)
    
    vwr = napari.Viewer()
    vwr.add_image(
        output, contrast_limits=[min_int, max_int], visible=1, 
        blending="additive", rgb=isRGB,
        ) 