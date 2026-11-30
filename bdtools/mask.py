#%% Imports -------------------------------------------------------------------

import os
import numpy as np
from joblib import Parallel, delayed 

# bdtools
from bdtools.norm import norm_pct
from bdtools.conn import lbl_conn
from bdtools.check import Check

# skimage
from skimage.measure import label, regionprops
from skimage.morphology import skeletonize
from skimage.segmentation import find_boundaries

# scipy
from scipy.ndimage import label as ndi_label, maximum as ndi_maximum
from scipy.ndimage import distance_transform_edt, find_objects, center_of_mass

#%% Function : get_edt() ------------------------------------------------------

def get_edt(
    arr,
    is3D=False,
    reference="outlines",
    mode="foreground",
    normalize="object",
    invert=False,
    parallel=True,
    ):

    """
    Euclidean distance tranform based on scipy.ndimage distance_transform_edt().
    Compute Euclidean distance tranform (edt) for boolean or integer labeled
    mask array. If boolean, edt is applied over the entire array, whereas if
    labeled, edt is applied individually for each objects.

    Parameters
    ----------
    arr : 2D ndarray, 3D ndarray or list of ndarrays (bool or int)
        If boolean, True foreground, False background.
        If labeled, non-zero integers foreground, 0 background.
        If list, each element is processed independently (2D and 3D arrays
        can be mixed) and a list is returned.

    is3D : bool, default=False
        Only relevant for 3D ndarray(s), 2D ndarray(s) are always processed
        as single 2D images.
        - False : 3D arr is a stack of 2D images, each processed independently.
        - True : 3D arr is a real 3D volume, processed as a whole.

    reference : str, default="outlines"
        Reference from which edt is computed.
        - "outlines" : boundaries of bool/labeled objects
        - "centroids" : centroids of bool/labeled objects

    mode : str, default="foreground"
        Portion of the input array to be process
        - "both" : consider the all image.
        - "foreground" : consider only foreground pixels.
        - "background" : consider only background pixels.

    normalize : str, default="object"
        - "none" : no normalization.
        - "global" : 0 to 1 normalization globally over the entire array.
        - "object" : 0 to 1 normalization for each object individually.
        - "object" normalization is only compatible with process "foreground".

    invert : bool, default=False
        Invert edt values if normalized

    parallel : bool, default=True
        Multithreaded computation.

    Returns
    -------
    edt : 2D ndarray, 3D ndarray or list of ndarrays (float32)
        Euclidean distance tranform of the input array.

    """

    # Checks ------------------------------------------------------------------

    # Parameter : reference, process, normalize
    Check(
        reference, name="reference", ctype=str,
        vvalue=("outlines", "centroids")
        )
    Check(
        mode, name="mode", ctype=str,
        vvalue=("foreground", "background", "both")
        )
    Check(
        normalize, name="normalize", ctype=str,
        vvalue=("none", "global", "object")
        )
    Check(invert, name="invert", ctype=bool)
    Check(is3D, name="is3D", ctype=bool)
    Check(parallel, name="parallel", ctype=bool)

    # Parameter : compatibility
    if not mode == "foreground" and normalize == "object":
        raise ValueError(
            "'object' normalization is only compatible with process 'foreground'"
            )
    if invert and normalize == "none":
        raise ValueError(
            "invert requires 'global' or 'object' normalization"
            )

    # Parameter : arr (ndarray or list of ndarrays)
    for a in (arr if isinstance(arr, list) else [arr]):
        Check(
            a, name="arr", ctype=np.ndarray, dtype=(int, bool), ndim=(2, 3))

    # Initialize --------------------------------------------------------------

    nthreads = os.cpu_count() or 1

    # Nested function(s) ------------------------------------------------------

    def run(process, items, parallel, nchunks=None):

        # Run process over items, multithreaded by chunks of items if parallel
        if not parallel or len(items) < 2:
            process(items)
            return
        nchunks = min(len(items), nchunks or nthreads * 4)
        Parallel(n_jobs=-1, prefer="threads")(
            delayed(process)(items[i::nchunks]) for i in range(nchunks))

    def get_labels(arr):
        if arr.dtype == bool:
            return label(arr)
        fg = arr[arr != 0]
        if np.all(fg == fg[0]): # Label if binary (single non-zero value)
            return label(arr)
        return arr

    def get_outlines(arr):

        # Inner boundaries (same as skimage find_boundaries(mode="inner")) :
        # foreground pixels with at least one 1-connected neighbor of a
        # different value, computed with array shifts along each axis
        out = np.zeros(arr.shape, dtype=bool)
        for ax in range(arr.ndim):
            slc0 = [slice(None)] * arr.ndim; slc0[ax] = slice(1, None)
            slc1 = [slice(None)] * arr.ndim; slc1[ax] = slice(None, -1)
            slc0, slc1 = tuple(slc0), tuple(slc1)
            diff = arr[slc0] != arr[slc1]
            out[slc0] |= diff
            out[slc1] |= diff
        out &= arr != 0

        return out

    def get_centroids(arr):

        # Get sequential labels (keeps bincount small)
        seq = arr.ravel()
        if seq.max() > seq.size:
            _, seq = np.unique(seq, return_inverse=True)
        seq = seq.reshape(arr.shape)

        # Get centroids coords (one pass per axis, no per-object loop)
        counts = np.bincount(seq.ravel())
        lbls = np.flatnonzero(counts[1:]) + 1
        ctrs = np.zeros((counts.size, arr.ndim), dtype=int)
        for ax, idx in enumerate(np.ogrid[tuple(slice(s) for s in arr.shape)]):
            idx_flat = np.broadcast_to(idx, arr.shape).ravel()
            sums = np.bincount(
                seq.ravel(), weights=idx_flat, minlength=counts.size)
            ctrs[lbls, ax] = np.round(sums[lbls] / counts[lbls])

        # Get centroids array
        ctd = np.zeros(arr.shape, dtype=bool)
        ctd[tuple(ctrs[lbls].T)] = True

        return seq, lbls, ctrs, ctd

    def get_centroids_edt_object(seq, lbls, ctrs, parallel):

        # Distance from the centroid(s) lying within each object (same as a
        # bounding box edt), computed directly from point coordinates :
        # - 1 centroid within object : distance to this point (vectorized)
        # - 0 centroid within object : scipy distance_transform_edt() without
        #   any zero returns distances to a phantom point located at
        #   (start0 - 1, start1, start2) of the bounding box, reproduced here
        # - n centroids within object : min distance to these points (rare)

        edt = np.zeros(seq.shape, dtype="float32")
        nlbl = ctrs.shape[0]

        # Centroid(s) within each object
        host = seq[tuple(ctrs[lbls].T)] # object containing each centroid
        nsrc = np.bincount(host, minlength=nlbl)
        pts = np.zeros((nlbl, seq.ndim), dtype=int)
        single = np.zeros(nlbl, dtype=bool)
        one = (host > 0) & (nsrc[host] == 1)
        pts[host[one]] = ctrs[lbls[one]]
        single[host[one]] = True
        nosrc, multi = lbls[nsrc[lbls] == 0], lbls[nsrc[lbls] >= 2]
        if nosrc.size or multi.size:
            bboxes = find_objects(seq)
        for lbl in nosrc:
            bbox_slc = bboxes[lbl - 1]
            pts[lbl] = [s.start for s in bbox_slc]
            pts[lbl, 0] -= 1
            single[lbl] = True

        # Objects with a single (real or phantom) point (vectorized)
        def process(chunks):
            for z0, z1 in chunks:
                chunk_seq = seq[z0:z1]
                chunk_msk = single[chunk_seq]
                coords = np.nonzero(chunk_msk)
                chunk_lbl = chunk_seq[chunk_msk]
                sqd = np.zeros(chunk_lbl.size, dtype="int64")
                for ax, c in enumerate(coords):
                    c = c + z0 if ax == 0 else c
                    sqd += (c - pts[chunk_lbl, ax]) ** 2
                edt[z0:z1][chunk_msk] = np.sqrt(sqd)

        n = seq.shape[0]
        bounds = np.linspace(0, n, min(n, nthreads * 4) + 1).astype(int)
        run(process, list(zip(bounds[:-1], bounds[1:])), parallel)

        # Objects with several points (min distance within bounding box)
        for lbl in multi:
            bbox_slc = bboxes[lbl - 1]
            bbox_msk = (seq[bbox_slc] == lbl)
            bbox_pts = ctrs[lbls[host == lbl]]
            grid = np.ogrid[tuple(slice(s.start, s.stop) for s in bbox_slc)]
            sqd = np.full(bbox_msk.shape, np.iinfo("int64").max)
            for p in bbox_pts:
                sqd = np.minimum(sqd, sum((g - c) ** 2 for g, c in zip(grid, p)))
            edt[bbox_slc][bbox_msk] = np.sqrt(sqd[bbox_msk])

        return edt

    def get_edt_chunks(ref, msk, parallel):

        # Exact edt from ref (bool) computed by chunks along the longest axis.
        # Each chunk is padded with a margin which is doubled until values
        # within msk (pixels of interest) are <= margin : any ref pixel
        # outside the padded chunk is then necessarily farther.

        ax, n = int(np.argmax(ref.shape)), max(ref.shape)
        nchunks = min(nthreads, n // 32)
        if not parallel or nchunks < 2:
            return distance_transform_edt(~ref).astype("float32")

        def ax_slc(start, stop):
            s = [slice(None)] * ref.ndim; s[ax] = slice(start, stop)
            return tuple(s)

        edt = np.empty(ref.shape, dtype="float32")
        bounds = np.linspace(0, n, nchunks + 1).astype(int)

        def process(chunks):
            for i in chunks:
                c0, c1 = bounds[i], bounds[i + 1]
                chunk_msk = None if msk is None else msk[ax_slc(c0, c1)]
                margin = 16
                while True:
                    p0, p1 = max(0, c0 - margin), min(n, c1 + margin)
                    full = (p0 == 0 and p1 == n)
                    chunk_ref = ref[ax_slc(p0, p1)]
                    if chunk_ref.any() or full:
                        chunk_edt = distance_transform_edt(~chunk_ref)
                        chunk_edt = chunk_edt[ax_slc(c0 - p0, c1 - p0)]
                        vals = (
                            chunk_edt if chunk_msk is None
                            else chunk_edt[chunk_msk]
                            )
                        if full or vals.size == 0 or vals.max() <= margin:
                            break
                    margin *= 2
                edt[ax_slc(c0, c1)] = chunk_edt

        run(process, list(range(nchunks)), parallel, nchunks=nchunks)

        return edt

    def get_edt_3D(ref, msk, parallel):

        # Exact 3D edt from ref (bool) using separability of squared edt :
        # (1) 2D edt of each z slice (independent)
        # (2) d²(z) = min over dz of d2D²(z + dz) + dz² (independent columns)
        # As 3D edt <= 2D edt, dz range is bounded by the max 2D edt within
        # msk (pixels of interest). Fallback on chunked edt if unbounded.

        nz = ref.shape[0]

        # (1) 2D squared edt per slice
        sqd = np.empty(ref.shape, dtype="float32")
        def process_2D(zs):
            for z in zs:
                if ref[z].any():
                    sqd[z] = np.round(distance_transform_edt(~ref[z]) ** 2)
                else:
                    sqd[z] = np.inf
        run(process_2D, list(range(nz)), parallel)

        # dz range
        vals = sqd if msk is None else sqd[msk]
        sqd_max = vals.max() if vals.size else 0
        if not np.isfinite(sqd_max) or sqd_max > 64 ** 2:
            return get_edt_chunks(ref, msk, parallel)
        dz_max = min(int(np.ceil(np.sqrt(sqd_max))), nz - 1)

        # (2) Pass along z (by chunks along y)
        edt = np.empty(ref.shape, dtype="float32")
        def process_z(ys):
            for y0, y1 in ys:
                src = sqd[:, y0:y1]
                dst = src.copy()
                for dz in range(1, dz_max + 1):
                    np.minimum(dst[dz:], src[:-dz] + dz * dz, out=dst[dz:])
                    np.minimum(dst[:-dz], src[dz:] + dz * dz, out=dst[:-dz])
                edt[:, y0:y1] = np.sqrt(dst, dtype="float64")
        ny = ref.shape[1]
        bounds = np.linspace(0, ny, min(ny, nthreads * 4) + 1).astype(int)
        run(process_z, list(zip(bounds[:-1], bounds[1:])), parallel)

        return edt

    def norm_object(edt, arr, parallel):

        # 0 to 1 normalization for each object (1-connected components)

        def process(tasks):
            for lbl, bbox_slc in tasks:
                bbox_msk = (arr[bbox_slc] == lbl)
                bbox_edt = edt[bbox_slc] # view, edited in place
                bbox_cmp, ncmp = ndi_label(bbox_msk) # 1-connectivity
                if ncmp == 1:
                    bbox_edt[bbox_msk] /= max(1, bbox_edt[bbox_msk].max())
                else:
                    maxs = np.ones(ncmp + 1, dtype=edt.dtype)
                    maxs[1:] = np.maximum(1, ndi_maximum(
                        bbox_edt, bbox_cmp, np.arange(1, ncmp + 1)))
                    bbox_edt[bbox_msk] /= maxs[bbox_cmp[bbox_msk]]

        def process_vectorized():
            lbl = label(arr, connectivity=1)
            lbl_flat, edt_flat = lbl.ravel(), edt.reshape(-1) # view
            idx = np.flatnonzero(lbl_flat)
            lbl_fg = lbl_flat[idx]
            order = np.argsort(lbl_fg, kind="stable")
            lbl_srt = lbl_fg[order]
            starts = np.flatnonzero(np.r_[True, lbl_srt[1:] != lbl_srt[:-1]])
            maxs = np.ones(lbl.max() + 1, dtype=edt.dtype)
            maxs[lbl_srt[starts]] = np.maximum.reduceat(
                edt_flat[idx][order], starts)
            edt_flat[idx] /= np.maximum(1, maxs)[lbl_fg]

        tasks = [
            (lbl, bbox_slc)
            for lbl, bbox_slc in enumerate(find_objects(arr), start=1)
            if bbox_slc is not None
            ]

        # Many small objects : vectorized, otherwise : (parallel) object loop
        edt = np.ascontiguousarray(edt)
        if arr.ndim == 2 or len(tasks) > 5000:
            process_vectorized()
        else:
            tasks.sort(
                key=lambda t: -np.prod([s.stop - s.start for s in t[1]]))
            run(process, tasks, parallel)

        return edt

    def _get_edt(arr, parallel):

        # Skip if empty
        if np.all(arr == arr.flat[0]):
            return np.zeros(arr.shape, dtype="float32")
        arr = get_labels(arr)

        # Pixels of interest (values outside msk are discarded)
        if mode == "foreground": msk = arr != 0
        if mode == "background": msk = arr == 0
        if mode == "both"      : msk = None

        if reference == "outlines":
            out = get_outlines(arr)
            if arr.ndim == 3:
                edt = get_edt_3D(out, msk, parallel)
            else:
                edt = get_edt_chunks(out, msk, parallel)

        if reference == "centroids":
            seq, lbls, ctrs, ctd = get_centroids(arr)
            if normalize == "object" and mode == "foreground":
                edt = get_centroids_edt_object(seq, lbls, ctrs, parallel)
            else:
                edt = get_edt_chunks(ctd, msk, parallel)

        if mode == "foreground": edt[~msk] = 0
        if mode == "background": edt[~msk] = 0

        if normalize == "global":
            edt = norm_pct(
                edt, pct_low=0, pct_high=100,
                mask=msk if mode == "background" else arr != 0,
                )
            if invert:
                edt = 1 - edt

        if normalize == "object" and mode == "foreground":
            edt = norm_object(edt, arr, parallel)
            if invert:
                edt = 1 - edt
                edt[arr == 0] = 0

        return edt.astype("float32", copy=False)

    def _get_edt_any(arr):
        if arr.ndim == 3 and not is3D: # stack of 2D images
            edt = np.empty(arr.shape, dtype="float32")
            def process(zs):
                for z in zs:
                    edt[z] = _get_edt(arr[z], parallel=False)
            run(process, list(range(arr.shape[0])), parallel, nchunks=nthreads)
            return edt
        return _get_edt(arr, parallel) # 2D image or 3D volume

    # Execute -----------------------------------------------------------------

    if isinstance(arr, list):
        return [_get_edt_any(a) for a in arr]

    return _get_edt_any(arr)

#%% Function : get_skeletons() ------------------------------------------------

def get_skeletons(arr, is3D=False, parallel=True):

    """
    Skeletonize based on skimage.morphology skeletonize().
    Compute skeleton for boolean or integer labelled mask array. Touching
    objects are first separated by removing their inner boundaries, and each
    resulting object is then skeletonized independently.

    Parameters
    ----------
    arr : 2D ndarray, 3D ndarray or list of ndarrays (bool or int)
        Boolean : True foreground, False background.
        Labelled : non-zero integers objects, 0 background.
        If list, each element is processed independently (2D and 3D arrays
        can be mixed) and a list is returned.

    is3D : bool, default=False
        Only relevant for 3D ndarray(s), 2D ndarray(s) are always processed
        as single 2D images.
        - False : 3D arr is a stack of 2D images, each processed independently.
        - True : 3D arr is a real 3D volume, processed as a whole.

    parallel : bool, default=True
        Multithreaded computation (over images for stacks of 2D images, over
        objects for 3D volumes).

    Returns
    -------
    skel : 2D ndarray, 3D ndarray or list of ndarrays (bool)
        Skeleton of the input array.

    """

    # Checks ------------------------------------------------------------------

    # Parameter : is3D, parallel
    Check(is3D, name="is3D", ctype=bool)
    Check(parallel, name="parallel", ctype=bool)

    # Parameter : arr (ndarray or list of ndarrays)
    for a in (arr if isinstance(arr, list) else [arr]):
        Check(
            a, name="arr", ctype=np.ndarray, dtype=(int, bool), ndim=(2, 3))

    # Initialize --------------------------------------------------------------

    nthreads = os.cpu_count() or 1

    # Nested function(s) ------------------------------------------------------

    def run(process, items, parallel):

        # Run process over items, multithreaded by chunks of items if parallel
        if not parallel or len(items) < 2:
            process(items)
            return
        nchunks = min(len(items), nthreads * 4)
        Parallel(n_jobs=-1, prefer="threads")(
            delayed(process)(items[i::nchunks]) for i in range(nchunks))

    def get_outlines(arr):

        # Inner boundaries (same as skimage find_boundaries(mode="inner")) :
        # foreground pixels with at least one 1-connected neighbor of a
        # different value, computed with array shifts along each axis
        out = np.zeros(arr.shape, dtype=bool)
        for ax in range(arr.ndim):
            slc0 = [slice(None)] * arr.ndim; slc0[ax] = slice(1, None)
            slc1 = [slice(None)] * arr.ndim; slc1[ax] = slice(None, -1)
            slc0, slc1 = tuple(slc0), tuple(slc1)
            diff = arr[slc0] != arr[slc1]
            out[slc0] |= diff
            out[slc1] |= diff
        out &= arr != 0

        return out

    def get_skel_object(msk, parallel):

        # Objects (fully connected components) never touch each other, even
        # diagonally, and skeletonize() only depends on the direct neighbors
        # of each pixel : each object can then be skeletonized independently
        # within its bounding box (padded by 1 pixel).

        skl = np.zeros(msk.shape, dtype=bool)
        lbl = label(msk)

        def process(tasks):
            for l, bbox_slc in tasks:
                bbox_slc = tuple(
                    slice(max(0, s.start - 1), min(n, s.stop + 1))
                    for s, n in zip(bbox_slc, msk.shape)
                    )
                bbox_skl = skeletonize(lbl[bbox_slc] == l)
                skl[bbox_slc][bbox_skl] = True # disjoint pixels

        tasks = [
            (l, bbox_slc)
            for l, bbox_slc in enumerate(find_objects(lbl), start=1)
            if bbox_slc is not None
            ]
        tasks.sort(key=lambda t: -np.prod([s.stop - s.start for s in t[1]]))
        run(process, tasks, parallel)

        return skl

    def _get_skel(arr, parallel):

        # Skip if empty
        if np.all(arr == arr.flat[0]):
            return np.zeros(arr.shape, dtype=bool)

        # Separate touching objects (remove inner boundaries)
        msk = (arr != 0) & ~get_outlines(arr)
        if not msk.any():
            return np.zeros(arr.shape, dtype=bool)

        if arr.ndim == 3 and parallel:
            return get_skel_object(msk, parallel)
        return skeletonize(msk)

    def _get_skel_any(arr):
        if arr.ndim == 3 and not is3D: # stack of 2D images
            skl = np.empty(arr.shape, dtype=bool)
            def process(zs):
                for z in zs:
                    skl[z] = _get_skel(arr[z], parallel=False)
            run(process, list(range(arr.shape[0])), parallel)
            return skl
        return _get_skel(arr, parallel) # 2D image or 3D volume

    # Execute -----------------------------------------------------------------

    if isinstance(arr, list):
        return [_get_skel_any(a) for a in arr]

    return _get_skel_any(arr)

#%% Function : process_mask() -------------------------------------------------

def process_masks(
        arr,
        is3D=False,
        method="binary",
        edt_parameters=None,
        parallel=True,
        ):

    """
    Process masks using the selected method.

    Parameters
    ----------
    arr : 2D ndarray, 3D ndarray or list of ndarrays (bool or int)
        Boolean : True foreground, False background.
        Labelled : non-zero integers objects, 0 background.
        If list, each element is processed independently (2D and 3D arrays
        can be mixed) and a list is returned.

    is3D : bool, default=False
        Only relevant for 3D ndarray(s), 2D ndarray(s) are always processed
        as single 2D images.
        - False : 3D arr is a stack of 2D images, each processed independently.
        - True : 3D arr is a real 3D volume, processed as a whole.
        
    method : str, default="binary"
        Select mask type output
        - "binary" : simple thresholding (arr > 0).
        - "edt" : object Euclidean Distance Transform, see get_edt().
        - "outlines" : object outlines.
        - "interfaces" : object interfaces (contact between objects).
        - "centroids" : object centroids.
        - "skeletons" : object skeletons, see get_skeletons().

    edt_parameters : dict, default=None
        See get_edt(). If None, {"reference" : "outlines",
        "mode" : "foreground", "normalize" : "object"}.

    parallel : bool, default=True
        Multithreaded computation.

    Returns
    -------
    prc : 2D ndarray, 3D ndarray or list of ndarrays (bool or float32)
        Processed masks output in the format of input arr.

    """

    # Checks ------------------------------------------------------------------

    # Parameter : arr (ndarray or list of ndarrays)
    for a in (arr if isinstance(arr, list) else [arr]):
        Check(
            a, name="arr", ctype=np.ndarray, dtype=(int, bool), ndim=(2, 3))

    # Parameter : method, is3D, parallel
    Check(
        method, name="method", ctype=str,
        vvalue=(
            "binary", "edt", "outlines", "interfaces", "centroids",
            "skeletons"
            )
        )
    Check(is3D, name="is3D", ctype=bool)
    Check(parallel, name="parallel", ctype=bool)

    # Parameter : edt_parameters
    if edt_parameters is None:
        edt_parameters = {
            "reference" : "outlines",
            "mode"      : "foreground",
            "normalize" : "object",
            }
    edt_parameters = {
        k : v for k, v in edt_parameters.items() 
        if k not in ("is3D", "parallel")
        }

    # Initialize --------------------------------------------------------------

    nthreads = os.cpu_count() or 1
    arrs = arr if isinstance(arr, list) else [arr]

    # Nested function(s) ------------------------------------------------------

    def run(process, items, parallel):

        # Run process over items, multithreaded by chunks of items if parallel
        if not parallel or len(items) < 2:
            process(items)
            return
        nchunks = min(len(items), nthreads * 4)
        Parallel(n_jobs=-1, prefer="threads")(
            delayed(process)(items[i::nchunks]) for i in range(nchunks))

    def get_outlines(arr):

        # Thick boundaries (same as skimage find_boundaries(mode="thick")) :
        # pixels with at least one 1-connected neighbor of a different value,
        # computed with array shifts along each axis
        out = np.zeros(arr.shape, dtype=bool)
        for ax in range(arr.ndim):
            slc0 = [slice(None)] * arr.ndim; slc0[ax] = slice(1, None)
            slc1 = [slice(None)] * arr.ndim; slc1[ax] = slice(None, -1)
            slc0, slc1 = tuple(slc0), tuple(slc1)
            diff = arr[slc0] != arr[slc1]
            out[slc0] |= diff
            out[slc1] |= diff

        return out

    def get_centroids(arr):

        # Label if binary (single non-zero value)
        fg = arr[arr != 0]
        if fg.size == 0:
            return np.zeros(arr.shape, dtype=bool)
        if arr.dtype == bool or np.all(fg == fg[0]):
            arr = label(arr, connectivity=1)

        # Get sequential labels (keeps bincount small)
        seq = arr.ravel()
        if seq.max() > seq.size:
            _, seq = np.unique(seq, return_inverse=True)
        seq = seq.ravel()

        # Get centroids coords (one pass per axis, no per-object loop)
        counts = np.bincount(seq)
        lbls = np.flatnonzero(counts[1:]) + 1
        coords = []
        for idx in np.ogrid[tuple(slice(s) for s in arr.shape)]:
            idx_flat = np.broadcast_to(idx, arr.shape).ravel()
            sums = np.bincount(seq, weights=idx_flat, minlength=counts.size)
            coords.append(np.round(sums[lbls] / counts[lbls]).astype(int))

        # Get centroids array
        ctd = np.zeros(arr.shape, dtype=bool)
        ctd[tuple(coords)] = True

        return ctd

    def _process(arr, parallel):

        # Single 2D image or 3D volume
        if method == "edt":
            return get_edt(
                arr, is3D=True, parallel=parallel, **edt_parameters)
        if method == "skeletons":
            return get_skeletons(arr, is3D=True, parallel=parallel)
        if method == "outlines":
            return get_outlines(arr)
        if method == "interfaces":
            return lbl_conn(arr, conn=2) > 1
        if method == "centroids":
            return get_centroids(arr)

    # Execute -----------------------------------------------------------------

    # Pixel-wise method (no splitting needed)
    if method == "binary":
        prcs = [arr > 0 for arr in arrs]
        return prcs if isinstance(arr, list) else prcs[0]

    # Allocate outputs
    dtype = "float32" if method == "edt" else bool
    prcs = [np.empty(arr.shape, dtype=dtype) for arr in arrs]

    # Split inputs in 2D images (i, z) & 3D volumes (i)
    imgs, vols = [], []
    for i, arr in enumerate(arrs):
        if arr.ndim == 2:
            imgs.append((i, None))
        elif not is3D:
            imgs += [(i, z) for z in range(arr.shape[0])]
        else:
            vols.append(i)

    # 2D images : parallel over images
    def process(items):
        for i, z in items:
            if z is None:
                prcs[i][...] = _process(arrs[i], parallel=False)
            else:
                prcs[i][z] = _process(arrs[i][z], parallel=False)
    run(process, imgs, parallel)

    # 3D volumes : one at a time, parallel within volume
    for i in vols:
        prcs[i][...] = _process(arrs[i], parallel=parallel)

    return prcs if isinstance(arr, list) else prcs[0]

#%% Execute -------------------------------------------------------------------

if __name__ == "__main__":
    
    # Imports -----------------------------------------------------------------
    
    import time
    import napari
    from data.load import load_data
        
    # Initialize --------------------------------------------------------------
    
    # Paths
    dataset = "em_mito"
    # dataset = "fluo_tissue"
    # dataset = "fluo_nuclei_instance"
    # dataset = "fluo_nuclei_semantic"
    # dataset = "sat_roads"
    
    # Load --------------------------------------------------------------------
    
    X, y = load_data(dataset=dataset, display=False)  
    
    if "nuclei_semantic" in dataset:
        y1 = label(y == 1)
        y2 = label(y == 2)
        y3 = label(y == 3) 
        y2[y2 > 0] += np.max(y1)
        y3[y3 > 0] += np.max(y2)
        y = y1 + y2 + y3
    if "nuclei" in dataset:
        y = list(y)
    if "em_mito" in dataset:
        is3D = True
    else:
        is3D = False
        
    # get_edt() ---------------------------------------------------------------
    
    get_edt_params = {
        "is3D"      : is3D,
        "reference" : "outlines",
        "mode"      : "foreground", 
        "normalize" : "object",
        "invert"    : False,
        "parallel"  : True,
        }
               
    t0 = time.time()
    print("get_edt() : ", end="", flush=True)
    
    output = get_edt(y, **get_edt_params)
    
    t1 = time.time()
    print(f"{t1 - t0:.3f}s")
        
    # get_skeletons() ---------------------------------------------------------
        
    # get_skeletons_params = {
    #     "is3D"     : is3D,
    #     "parallel" : True,
    #     }
            
    # t0 = time.time()
    # print("get_skeletons() : ", end="", flush=True)
    
    # output = get_skeletons(y, **get_skeletons_params)
    
    # t1 = time.time()
    # print(f"{t1 - t0:.3f}s")
       
    # process_mask() ----------------------------------------------------------
    
    # process_masks_params = {
    #     "method"         : "skeletons",
    #     "is3D"           : True,
    #     "edt_parameters" : None,
    #     "parallel"       : True,
    #     }
    
    # t0 = time.time()
    # print("process_mask() : ", end="", flush=True)
    
    # output = process_masks(y, **process_masks_params)
    
    # t1 = time.time()
    # print(f"{t1 - t0:.3f}s")
        
    # Display -----------------------------------------------------------------
    
    if isinstance(y, list):
        if "fluo_tissue" in dataset:
            y_dsp = y[0]
            output_dsp = output[0]
        else:
            y_dsp = np.stack(y)
            output_dsp = np.stack(output)
    else:
        y_dsp = y
        output_dsp = output
    
    vwr = napari.Viewer()
    vwr.add_labels(y_dsp, visible=1, opacity=0.5)
    vwr.add_image(output_dsp, blending="additive", visible=1) 
    