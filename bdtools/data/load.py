#%% Imports -------------------------------------------------------------------
    
import napari
import numpy as np
from skimage import io
from pathlib import Path

# bdtools
from bdtools.norm import norm_pct

# skimage
from skimage.measure import label

#%% Function : load_data() ----------------------------------------------------

# chess_class_map = {
    
#     "bis_b" :  0, "bis_w" :  1,
#     "kin_b" :  2, "kin_w" :  3,
#     "kni_b" :  4, "knt_w" :  5,
#     "paw_b" :  6, "paw_w" :  7,
#     "que_b" :  8, "que_w" :  9,
#     "roo_b" : 10, "roo_w" : 11,
    
#     }

"""
- split : "trn" or "val", selects *_trn.tif or *_val.tif files
  returns X, y = None, None if no files are found for the split
"""

def load_data(dataset="em_mito", split="trn", display=False):

    # Nested function(s) ------------------------------------------------------

    def read_images(paths):
        data = [io.imread(path) for path in paths]
        if len(data) == 1:
            return data[0]
        return data

    def prep_mask(msk):

        # Stack of independent 2D images : label each image separately
        if msk.ndim == 3:
            out = [prep_mask(m) for m in msk]
            offset = 0
            for o in out: # unique labels across the stack
                o[o > 0] += offset
                offset = max(offset, o.max())
            return np.stack(out)

        out = np.zeros_like(msk, dtype=np.int32)
        offset = 0
        for val in (1, 2, 3):
            lbl = label(msk == val)
            lbl[lbl > 0] += offset
            out += lbl
            offset = out.max()
        return out

    def first(data):
        return data[0] if isinstance(data, list) else data

    # Execute -----------------------------------------------------------------

    X, y = None, None

    # Paths
    root_path = Path(r"C:\Users\bdeha\Projects\bdtools\_local")
    data_path = root_path / dataset
    X_paths = sorted(data_path.glob(f"*raw_{split}.tif"))
    y_paths = sorted(data_path.glob(f"*msk_{split}.tif"))

    # Load X data
    if X_paths:
        X = read_images(X_paths)
        if dataset in ["sat_roads", "chess_class"]:
            if isinstance(X, list):
                X = [x.astype("float32") / 255 for x in X]
            else:
                X = X.astype("float32") / 255
        else:
            X = norm_pct(X, pct_low=0.01, pct_high=99.9, sample_fraction=1)

    # Load y data
    if dataset == "chess_class":
        if X is not None:
            y = np.repeat(np.arange(12), 25)  # class labels, no mask files
    elif y_paths:
        y = read_images(y_paths)
        if dataset == "fluo_nuclei_semantic":
            y = [prep_mask(m) for m in y] if isinstance(y, list) else prep_mask(y)

    # Display
    if display and (X is not None or y is not None):
        vwr = napari.Viewer()
        if X is not None:
            vwr.add_image(first(X), name="X")
        if y is not None and dataset != "chess_class":
            vwr.add_labels(first(y), name="y")

    return X, y

#%% Execute -------------------------------------------------------------------

if __name__ == "__main__":
    
    # Parameters
    display = 1

    # Paths
    dataset = "skel_wdisk"
    # dataset = "em_mito"
    # dataset = "fluo_tissue"
    # dataset = "fluo_nuclei_instance"
    # dataset = "fluo_nuclei_semantic"
    # dataset = "sat_roads"
    # dataset = "chess_class"
    
    # Load data
    X, y = load_data(dataset, split="trn", display=display)
