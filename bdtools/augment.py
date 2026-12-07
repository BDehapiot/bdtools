#%% Imports -------------------------------------------------------------------

import os
os.environ["NO_ALBUMENTATIONS_UPDATE"] = "1"

import numpy as np
import albumentations as A
from joblib import Parallel, delayed
from scipy.ndimage import gaussian_filter

#%% Defaults ------------------------------------------------------------------

DEFAULT_PARAMS = {

    # Gamma
    "gamma_low"          : 0.75,
    "gamma_high"         : 1.25,
    "gamma_chn"          : "independent",

    # Gaussian blur
    "gblur_sigma_low"    : 1,
    "gblur_sigma_high"   : 3,
    "gblur_chn"          : "shared",

    # Noise
    "noise_gain_low"     : 30,
    "noise_gain_high"    : 60,
    "noise_std_low"      : 3,
    "noise_std_high"     : 6,
    "noise_chn"          : "independent",

    # Grid distort
    "distort_steps_low"  : 1,
    "distort_steps_high" : 10,
    "distort_limit_low"  : 0.1,
    "distort_limit_high" : 0.5,

    }

_CHN_MODES = ("independent", "shared")

#%% Helpers -------------------------------------------------------------------

def _draw(rng_fn, low, high, nC, mode):
    """Draw one value per channel ("independent") or one for all ("shared")."""
    if mode == "independent":
        return np.asarray(rng_fn(low, high, size=nC), dtype=np.float32)
    return np.full(nC, rng_fn(low, high), dtype=np.float32)

#%% Transforms (images are always handled as (H, W, C)) -----------------------

def _gamma(img, rng, p):
    nC = img.shape[-1]
    gamma = _draw(rng.uniform, p["gamma_low"], p["gamma_high"], nC, p["gamma_chn"])
    mean0 = img.mean(axis=(0, 1))
    img = np.power(img, gamma)                      # broadcast on channels
    mean1 = img.mean(axis=(0, 1))
    img *= np.divide(mean0, mean1, out=np.ones_like(mean0), where=mean1 > 0)
    return img

def _gblur(img, rng, p):
    nC = img.shape[-1]
    lo, hi = p["gblur_sigma_low"], p["gblur_sigma_high"]
    if p["gblur_chn"] == "shared":
        s = rng.uniform(lo, hi)
        return gaussian_filter(img, sigma=(s, s, 0), mode="nearest")
    sigma = rng.uniform(lo, hi, size=nC)
    out = np.empty_like(img)
    for c in range(nC):
        out[..., c] = gaussian_filter(img[..., c], sigma[c], mode="nearest")
    return out

def _noise(img, rng, p):
    nC = img.shape[-1]
    gain = _draw(rng.uniform, p["noise_gain_low"], p["noise_gain_high"], nC, p["noise_chn"])
    div  = _draw(rng.uniform, p["noise_std_low"], p["noise_std_high"], nC, p["noise_chn"])
    scale = img.std(axis=(0, 1)) / div
    # Poisson (shot) noise : negative values are clipped (Poisson needs lam >= 0)
    img = rng.poisson(np.maximum(img, 0) * gain).astype(np.float32) / gain
    # Gaussian (read) noise
    img += rng.standard_normal(img.shape, dtype=np.float32) * scale
    return img

def _flip(img, msk, rng):
    if rng.random() < 0.5:
        img = img[::-1]
        if msk is not None: msk = msk[::-1]
    if rng.random() < 0.5:
        img = img[:, ::-1]
        if msk is not None: msk = msk[:, ::-1]
    if img.shape[0] == img.shape[1] and rng.random() < 0.5:
        k = rng.choice((-1, 1))
        img = np.rot90(img, k=k, axes=(0, 1))
        if msk is not None: msk = np.rot90(msk, k=k, axes=(0, 1))
    return img, msk

def _distort(img, msk, rng, p):
    steps = int(rng.integers(p["distort_steps_low"], p["distort_steps_high"]))
    limit = float(rng.uniform(p["distort_limit_low"], p["distort_limit_high"]))
    tf = A.Compose(
        [A.GridDistortion(num_steps=steps, distort_limit=limit, p=1)],
        seed=int(rng.integers(2**31)),   # reproducible with `seed`
        )
    data = {"image": np.ascontiguousarray(img)}
    if msk is not None:
        # OpenCV remap does not support uint32 -> go through int64
        data["mask"] = np.ascontiguousarray(
            msk.astype(np.int64) if msk.dtype == np.uint32 else msk)
    out = tf(**data)
    if msk is None:
        return out["image"], None
    return out["image"], out["mask"].astype(msk.dtype, copy=False)

#%% Function : augment() ------------------------------------------------------

def augment(
        imgs,
        iterations=100,
        msks=None,
        params=None,
        gamma_p=0.5,
        gblur_p=0.5,
        noise_p=0.5,
        flip_p=0.5,
        distort_p=0.5,
        balance=False,
        preserve_range=True,
        seed=None,
        n_jobs=-1,
        ):

    """
    Augment images and masks using random transformations.

    Applied (in this order) :

        - adjust gamma        (image only)
        - gaussian blur       (image only)
        - flip / rot90        (image & mask)
        - grid distort        (image & mask, via albumentations)
        - Poisson + gaussian noise (image only, applied last so that it is
          not smoothed by the distortion interpolation)

    Parameters
    ----------
    imgs : 3D (N, H, W) or 4D (N, H, W, C) ndarray
        Input images. Must be non-negative if gamma or noise is used.

    iterations : int
        Number of augmented samples to generate.

    msks : None, 1D ndarray (int) or ndarray (N, H, W[, C])
        None        : images only.
        1D (int)    : class labels (classification), returned resampled.
        nD          : masks, transformed with the spatial transforms.

    params : dict
        Partial or full override of DEFAULT_PARAMS.

    gamma_p, gblur_p, noise_p, flip_p, distort_p : float (0 to 1)
        Probability to apply each transformation.

    balance : bool
        Evenly sample classes (only with 1D class labels).

    preserve_range : bool
        Linearly map the 0.01-99.99 percentiles of the augmented image onto
        those of the source image, then clip to the source [min, max].

    seed : int or None
        Seed for full reproducibility (numpy + albumentations).

    n_jobs : int
        Number of threads.

    Returns
    -------
    imgs                 (float32)
    imgs, msks           if masks were given
    imgs, clss           if class labels were given

    """

    # Parameters --------------------------------------------------------------

    p = {**DEFAULT_PARAMS, **(params or {})}
    for key in ("gamma_chn", "gblur_chn", "noise_chn"):
        if p[key] not in _CHN_MODES:
            raise ValueError(f"params['{key}'] must be one of {_CHN_MODES}")

    imgs = np.asarray(imgs, dtype=np.float32)     # no copy if already float32
    if imgs.ndim not in (3, 4):
        raise ValueError("imgs must be 3D (N, H, W) or 4D (N, H, W, C)")
    if (gamma_p > 0 or noise_p > 0) and imgs.min() < 0:
        raise ValueError("gamma / noise require non-negative images")

    clss = None
    if msks is not None:
        msks = np.asarray(msks)
        if msks.ndim == 1:
            clss, msks = msks, None
        elif msks.shape[:3] != imgs.shape[:3]:
            raise ValueError("msks must have shape (N, H, W[, C]) matching imgs")

    ss = np.random.SeedSequence(seed)
    rng = np.random.default_rng(ss)

    # Sample indexes ----------------------------------------------------------

    if clss is not None and balance:
        cls_unique = np.unique(clss)
        n_per_cls = -(-iterations // len(cls_unique))   # ceil
        idxs = np.concatenate([
            rng.choice(np.flatnonzero(clss == c), size=n_per_cls)
            for c in cls_unique
            ])
        idxs = rng.permutation(idxs)[:iterations]
    else:
        idxs = rng.integers(0, imgs.shape[0], size=iterations)

    # Source stats (computed once per source image, not per sample) -----------

    stats = None
    if preserve_range:
        uniq = np.unique(idxs)
        def _stats(i):
            img = imgs[i]
            lo, hi = np.percentile(img, [0.01, 99.99])
            return img.min(), img.max(), lo, hi
        res = Parallel(n_jobs=n_jobs, backend="threading")(
            delayed(_stats)(i) for i in uniq)
        stats = dict(zip(uniq.tolist(), res))

    # Outputs (pre-allocated, written in place by the workers) ----------------

    out_imgs = np.empty((iterations, *imgs.shape[1:]), dtype=np.float32)
    out_msks = None if msks is None else np.empty(
        (iterations, *msks.shape[1:]), dtype=msks.dtype)

    # Worker ------------------------------------------------------------------

    def _augment(k, child_ss):

        r = np.random.default_rng(child_ss)
        i = idxs[k]
        img = imgs[i]
        msk = None if msks is None else msks[i]
        shape = img.shape
        if img.ndim == 2:
            img = img[..., None]                # always (H, W, C) internally

        if r.random() < gamma_p:
            img = _gamma(img, r, p)
        if r.random() < gblur_p:
            img = _gblur(img, r, p)
        if r.random() < flip_p:
            img, msk = _flip(img, msk, r)
        if r.random() < distort_p:
            img, msk = _distort(img, msk, r, p)
        if r.random() < noise_p:
            img = _noise(img, r, p)

        if preserve_range:
            min0, max0, lo0, hi0 = stats[i]
            lo1, hi1 = np.percentile(img, [0.01, 99.99])
            if hi1 > lo1:
                img = (img - lo1) * ((hi0 - lo0) / (hi1 - lo1)) + lo0
            img = np.clip(img, min0, max0)

        out_imgs[k] = img.reshape(shape) if img.shape != shape else img
        if msk is not None:
            out_msks[k] = msk.reshape(out_msks.shape[1:])

    Parallel(n_jobs=n_jobs, backend="threading")(
        delayed(_augment)(k, cs) for k, cs in enumerate(ss.spawn(iterations)))

    # Outputs -----------------------------------------------------------------

    if out_msks is not None:
        return out_imgs, out_msks
    if clss is not None:
        return out_imgs, clss[idxs]
    return out_imgs


#%% Execute -------------------------------------------------------------------

if __name__ == "__main__":
    
    # Imports -----------------------------------------------------------------
    
    import time
    import napari
    from bdtools.data.load import load_data
    from bdtools.mask import process_masks
    from skimage.transform import downscale_local_mean
    
    # Initialize --------------------------------------------------------------
    
    # Paths
    # dataset = "em_mito"
    # dataset = "fluo_tissue"
    dataset = "fluo_nuclei_instance"
    # dataset = "fluo_nuclei_semantic"
    # dataset = "sat_roads"
    # dataset = "chess_class"
    
    # Load --------------------------------------------------------------------
    
    # Load data
    X, y = load_data(dataset)
    
    # Downscale (optional)
    if dataset == "chess_class":
        X = downscale_local_mean(X, (1, 4, 4, 1))
        
    # augment() ---------------------------------------------------------------
      
    method = "binary"
    
    augment_params = {
        
        "iterations"     : 1024,
        "gamma_p"        : 0.5,
        "gblur_p"        : 0.5,
        "noise_p"        : 0.5,
        "flip_p"         : 0.5,
        "distort_p"      : 0.5,
        "balance"        : False,
        "preserve_range" : True,
        
        "params"     : {
            
            # Gamma
            "gamma_low"          : 0.75,
            "gamma_high"         : 1.25,
            "gamma_chn"          : "independent",
            
            # Gaussian blur
            "gblur_sigma_low"    : 1,
            "gblur_sigma_high"   : 3,
            "gblur_chn"          : "shared",
            
            # Noise
            "noise_gain_low"     : 30,
            "noise_gain_high"    : 60,
            "noise_std_low"      : 3,
            "noise_std_high"     : 6,
            "noise_chn"          : "shared",
            
            # Grid distort
            "distort_steps_low"  : 1,
            "distort_steps_high" : 10,
            "distort_limit_low"  : 0.1,
            "distort_limit_high" : 0.5,
            
            } 
        
        }
    
    # prepare_masks() ---------------------------------------------------------
    
    print("prepare_masks() : ", end="", flush=True)
    t0 = time.time()
    
    if y is not None:
        if isinstance(y, np.ndarray) and y.ndim > 1:
            y = process_masks(y, method=method).astype("float32")
    
    print(f"{time.time() - t0:.3f}s")
    
    # # Display
    # vwr = napari.Viewer()
    # vwr.add_image(y, visible=1, blending="additive") 
    
    # augment() ---------------------------------------------------------------
    
    t0 = time.time()
    print("augment() : ", end="", flush=True)
    
    outputs = augment(X, msks=y, **augment_params)
    
    print(f"{time.time() - t0:.3f}s")
    
    if y is not None:
        X_aug, y_aug = outputs
    else:
        X_aug = outputs
    
    # # Stats -------------------------------------------------------------------
    
    print(f"avg (raw) {np.mean(X):.3f} | (aug.) {np.mean(X_aug):.3f}")
    print(f"std (raw) {np.std(X):.3f} | (aug.) {np.std(X_aug):.3f}")
    print(f"min (raw) {np.min(X):.3f} | (aug.) {np.min(X_aug):.3f}")
    print(f"max (raw) {np.max(X):.3f} | (aug.) {np.max(X_aug):.3f}\n")
    
    # Display -----------------------------------------------------------------    
    
    vwr = napari.Viewer()
    contrast_limits = [
        np.percentile(X_aug, 0.01),
        np.percentile(X_aug, 99.99),
        ]
    if y is not None:
        if isinstance(y, np.ndarray) and y.ndim > 1:
            vwr.add_labels(
                y_aug.astype("uint8"), name="y_aug", visible=1,
                )
            vwr.grid.enabled = True
    vwr.add_image(
        X_aug, name="X_aug", visible=1,
        contrast_limits=contrast_limits,
        )
    vwr.reset_view()