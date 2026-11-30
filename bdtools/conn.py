#%% Imports -------------------------------------------------------------------

import numpy as np
from numba import njit, prange

# bdtools
from bdtools.check import Check

# scipy
from scipy.ndimage import label, generate_binary_structure

#%% Comments ------------------------------------------------------------------

'''
- works for 2D images, 3D volumes (is3D=True) and stacks of 2D images
  (is3D=False, each 2D image processed independently)
- conn follows scipy.ndimage generate_binary_structure() convention :
    - 2D : conn = 1 (4 neighbors), 2 (8 neighbors)
    - 3D : conn = 1 (6 neighbors), 2 (18 neighbors), 3 (26 neighbors)
- only neighboring pixels are considered (not the pixel itself)
'''

#%% Function: get_footprint() -------------------------------------------------

def get_footprint(ndim, conn, is3D=True, center=False):

    """
    Neighborhood footprint (bool) for a given dimension & connectivity.
    If ndim == 3 and is3D == False, 2D footprint in the middle z plane
    (no connection between z planes).
    """

    if ndim == 3 and not is3D:
        fp = np.zeros((3, 3, 3), dtype=bool)
        fp[1] = generate_binary_structure(2, conn)
    else:
        fp = generate_binary_structure(ndim, conn)
    fp[(1,) * ndim] = center

    return fp

#%% Function: pix_conn() ------------------------------------------------------

@njit(parallel=True, cache=True)
def count_nonzero(msk_flat, idx, offsets):

    # For each pixel idx, count non-zero pixels at idx + offsets
    out = np.zeros(idx.size, dtype=np.uint8)
    for i in prange(idx.size):
        n = 0
        for o in offsets:
            if msk_flat[idx[i] + o]:
                n += 1
        out[i] = n

    return out

def pix_conn(arr, conn=2, is3D=False):

    """
    Count number of non-zero connected pixels for non-zero pixels.

    Parameters
    ----------
    arr : 2D or 3D ndarray
        Skeleton/binary image.

    conn: int
        2D (or stack of 2D) :
        conn = 1, horizontal + vertical connected pixels (4).
        conn = 2, horizontal + vertical + diagonal connected pixels (8).
        3D (is3D=True) :
        conn = 1, face connected voxels (6).
        conn = 2, face + edge connected voxels (18).
        conn = 3, face + edge + corner connected voxels (26).

    is3D : bool, default=False
        Only relevant for 3D ndarray.
        - False : 3D arr is a stack of 2D images, each processed independently.
        - True : 3D arr is a real 3D volume, processed as a whole.

    Returns
    -------
    pconn : 2D or 3D ndarray (uint8)
        Processed image.
        Pixel intensity representing number of connected pixels.

    """

    # Checks
    Check(arr, name="arr", ctype=np.ndarray, dtype=(int, bool), ndim=(2, 3))
    Check(is3D, name="is3D", ctype=bool)
    ndim = 3 if (arr.ndim == 3 and is3D) else 2
    Check(conn, name="conn", ctype=int, vvalue=tuple(range(1, ndim + 1)))

    # Initialize
    msk = np.pad(arr > 0, pad_width=1, constant_values=0) # pad
    idx = np.flatnonzero(msk)
    pconn = np.zeros(msk.shape, dtype="uint8")

    if idx.size > 0:

        # Define kernel (flat offsets in padded array)
        fp = get_footprint(arr.ndim, conn, is3D=is3D)
        strides = np.array(msk.strides) // msk.itemsize
        offsets = (np.argwhere(fp) - 1) @ strides

        # Fill output (pconn)
        pconn.ravel()[idx] = count_nonzero(
            msk.ravel(), idx, offsets.astype(np.int64))

    return pconn[(slice(1, -1),) * arr.ndim] # un-pad

#%% Function: lbl_conn() ------------------------------------------------------

@njit(parallel=True, cache=True)
def count_unique_nonzero(lbl_flat, idx, offsets):

    # For each pixel idx, count unique non-zero labels at idx + offsets
    out = np.zeros(idx.size, dtype=np.uint8)
    for i in prange(idx.size):
        seen = np.empty(offsets.size, dtype=lbl_flat.dtype)
        n = 0
        for o in offsets:
            val = lbl_flat[idx[i] + o]
            if val != 0:
                new = True
                for k in range(n):
                    if seen[k] == val:
                        new = False
                        break
                if new:
                    seen[n] = val
                    n += 1
        out[i] = n

    return out

def lbl_conn(arr, conn=2, is3D=False):

    """
    Count number of connected different labels for non-zero pixels.

    Parameters
    ----------
    arr : 2D or 3D ndarray (bool or int)
        If boolean, skeleton/binary image, labels are the background regions
        (1-connected) delimited by the skeleton.
        If labeled, labels are the non-zero integers objects.

    conn: int
        2D (or stack of 2D) :
        conn = 1, horizontal + vertical connected pixels (4).
        conn = 2, horizontal + vertical + diagonal connected pixels (8).
        3D (is3D=True) :
        conn = 1, face connected voxels (6).
        conn = 2, face + edge connected voxels (18).
        conn = 3, face + edge + corner connected voxels (26).
        Only neighboring pixels are considered (not the pixel itself).

    is3D : bool, default=False
        Only relevant for 3D ndarray.
        - False : 3D arr is a stack of 2D images, each processed independently.
        - True : 3D arr is a real 3D volume, processed as a whole.

    Returns
    -------
    lconn : 2D or 3D ndarray (uint8)
        Processed image.
        Pixel intensity representing number of connected labels.

    """

    # Checks
    Check(arr, name="arr", ctype=np.ndarray, dtype=(int, bool), ndim=(2, 3))
    Check(is3D, name="is3D", ctype=bool)
    ndim = 3 if (arr.ndim == 3 and is3D) else 2
    Check(conn, name="conn", ctype=int, vvalue=tuple(range(1, ndim + 1)))

    # Initialize
    msk = arr > 0
    if np.issubdtype(arr.dtype, np.bool_):
        structure = get_footprint(arr.ndim, 1, is3D=is3D, center=True)
        lbl = label(~arr, structure=structure)[0] # 1-connected (per 2D image)
    else:
        lbl = arr
    msk = np.pad(msk, pad_width=1, constant_values=0) # pad
    lbl = np.pad(lbl, pad_width=1, constant_values=0) # pad
    idx = np.flatnonzero(msk)
    lconn = np.zeros(msk.shape, dtype="uint8")

    if idx.size > 0:

        # Define kernel (flat offsets in padded array)
        fp = get_footprint(arr.ndim, conn, is3D=is3D)
        strides = np.array(lbl.strides) // lbl.itemsize
        offsets = (np.argwhere(fp) - 1) @ strides

        # Fill output (lconn)
        lconn.ravel()[idx] = count_unique_nonzero(
            lbl.ravel(), idx, offsets.astype(np.int64))

    return lconn[(slice(1, -1),) * arr.ndim] # un-pad

#%% Execute -------------------------------------------------------------------

# if __name__ == "__main__":
        
#     # Imports
#     import time
#     import napari
#     from skimage import io
#     from pathlib import Path
    
#     # Paths
#     idx = "all"
#     dataset = "skel_wdisk"
#     # dataset = "fluo_tissue"
#     # dataset = "fluo_nuclei_instance"
#     # dataset = "fluo_nuclei_semantic"
#     data_path = Path.cwd().parent / "_local" / dataset
#     paths = list(data_path.rglob("*msk_trn.tif"))
    
#     # Open data
#     data = []
#     for path in paths:
#         data.append(io.imread(path))
#     if len(data) == 1:
#         data = data[0]
#     if "nuclei_semantic" in dataset:
#         data_1 = label(data == 1)
#         data_2 = label(data == 2)
#         data_3 = label(data == 3) 
#         data_2[data_2 > 0] += np.max(data_1)
#         data_3[data_3 > 0] += np.max(data_2)
#         data = data_1 + data_2 + data_3
#     if "nuclei" in dataset:
#         data = list(data)
#     if isinstance(idx, int):
#         data = data[idx]
    
#%% pix_conn() ----------------------------------------------------------------
    
    # # Parameters
    # conn = 2
    
    # # Initialize
    # if isinstance(data, list):
    #     arr = data[0]
    # else:
    #     arr = data

    # t0 = time.time()
    # print("pix_conn() : ", end="", flush=True)
    
    # pconn = pix_conn(arr, conn=conn)

    # t1 = time.time()
    # print(f"{t1 - t0:.3f}s")
    
    # # Display
    # vwr = napari.Viewer()
    # vwr.add_labels(arr, visible=1)
    # vwr.add_labels(pconn, blending="additive", visible=1)
    
#%% lab_conn() ----------------------------------------------------------------
    
    # # Parameters
    # conn = 2
    
    # # Initialize
    # if isinstance(data, list):
    #     arr = data[0]
    # else:
    #     arr = data

    # t0 = time.time()
    # print("lbl_conn() : ", end="", flush=True)
    
    # lconn = lbl_conn(arr, conn=conn)

    # t1 = time.time()
    # print(f"{t1 - t0:.3f}s")
    
    # # Display
    # vwr = napari.Viewer()
    # vwr.add_labels(arr, visible=1)
    # vwr.add_labels(lconn, blending="additive", visible=1)
    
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
    
    if isinstance(y, list):
        y = y[0]
    if "em_mito" in dataset:
        is3D = True
    else:
        is3D = False
    
    # pix_conn() --------------------------------------------------------------
        
    pix_conn_params = {
        "conn" : 1,
        "is3D" : is3D,
        }
            
    t0 = time.time()
    print("pix_conn() : ", end="", flush=True)
    
    output = pix_conn(y, **pix_conn_params)
    
    t1 = time.time()
    print(f"{t1 - t0:.3f}s")
    
    # lbl_conn() --------------------------------------------------------------
    
    # lbl_conn_params = {
    #     "conn" : 2,
    #     "is3D" : is3D,
    #     }
            
    # t0 = time.time()
    # print("lbl_conn() : ", end="", flush=True)
    
    # output = lbl_conn(y, **lbl_conn_params)
    
    # t1 = time.time()
    # print(f"{t1 - t0:.3f}s")
    
    # Display -----------------------------------------------------------------
        
    max_int = np.max(output)
    vwr = napari.Viewer()
    vwr.add_labels(y, opacity=0.5, visible=0)
    vwr.add_image(
        output, contrast_limits=[0, max_int], visible=1, 
        blending="additive", colormap="turbo",
        ) 
    
