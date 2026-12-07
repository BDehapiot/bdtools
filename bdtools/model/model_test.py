#%% Imports -------------------------------------------------------------------

import copy
import numpy as np
from pathlib import Path

# bdtools
from bdtools.data.load import load_data
from bdtools.model.model import Model

# skimage
from skimage.transform import downscale_local_mean

#%% Parameters : common -------------------------------------------------------

params_common = {

    # Paths -------------------------------------------------------------------

    "root_path"          : None,
    "model_name"         : None,

    # Prepare -----------------------------------------------------------------

    "patch_overlap"      : 0,

    # Train -------------------------------------------------------------------

    "display"            : 0,
    "epochs"             : 512,
    "validation_split"   : 0.2,
    "learning_rate"      : 0.0005,
    "patience"           : 128,

    # Augment -----------------------------------------------------------------

    "augment_iterations" : 1024,
    "augment_gamma_p"    : 0.0,
    "augment_gblur_p"    : 0.0,
    "augment_noise_p"    : 0.0,
    "augment_flip_p"     : 0.5,
    "augment_distort_p"  : 0.5,
    "augment_balance"    : False,

    "augment_parameters" : {

    # Gamma
    "gamma_low"          : 0.75,
    "gamma_high"         : 1.25,
    "gamma_chn"          : "independent",

    # Gaussian blur
    "gblur_sigma_low"    : 1,
    "gblur_sigma_high"   : 2,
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

    },

    }

#%% Parameters : datasets -----------------------------------------------------

params_dataset = {

    # em_mito -----------------------------------------------------------------
    # X : 3D (165, 768, 1024) uint8, y : binary mask (0, 255)

    "em_mito" : {
        "model_type"         : "sm",
        "input_shape"        : (None, None, 1),
        "loss"               : "mse",
        "metric"             : "mae",
        "backbone"           : "resnet18",
        "patch_size"         : 256,
        "mask_method"        : "edt",
        "batch_size"         : 16,
        },

    # fluo_tissue -------------------------------------------------------------
    # X : list of 2D (~900, ~850) uint16, y : binary mask (0, 1)

    "fluo_tissue" : {
        "model_type"         : "sm",
        "input_shape"        : (None, None, 1),
        "loss"               : "mse",
        "metric"             : "mae",
        "backbone"           : "resnet18",
        "patch_size"         : 256,
        "mask_method"        : "edt",
        "batch_size"         : 16,
        },

    # fluo_nuclei_instance ----------------------------------------------------
    # X : 3D (44, 128, 128) float32, y : labels (instances)

    "fluo_nuclei_instance" : {
        "model_type"         : "sm",
        "input_shape"        : (None, None, 1),
        "loss"               : "mse",
        "metric"             : "mae",
        "backbone"           : "resnet18",
        "patch_size"         : 128,
        "mask_method"        : "edt",
        "batch_size"         : 32,
        },

    # fluo_nuclei_semantic ----------------------------------------------------
    # X : 3D (100, 520, 696) uint16, y : semantic mask (0, 1, 2, 3)

    "fluo_nuclei_semantic" : {
        "model_type"         : "sm",
        "input_shape"        : (None, None, 1),
        "loss"               : "mse",
        "metric"             : "mae",
        "backbone"           : "resnet18",
        "patch_size"         : 256,
        "mask_method"        : "edt",
        "batch_size"         : 16,
        },

    # sat_roads ---------------------------------------------------------------
    # X : 4D (100, 400, 400, 3) uint8 (RGB), y : binary mask (0, 255)

    "sat_roads" : {
        "model_type"         : "sm",
        "input_shape"        : (None, None, 3),
        "loss"               : "bce",
        "metric"             : "iou",
        "backbone"           : "resnet18",
        "patch_size"         : 256,
        "mask_method"        : "binary",
        "batch_size"         : 16,
        },

    # chess_class -------------------------------------------------------------
    # X : 4D (300, 640, 640, 3) uint8 (RGB), y : class labels (12 classes)
    # X is downscaled (x4) before training (see Load)

    "chess_class" : {
        "model_type"         : "cls",
        "input_shape"        : (None, None, 3),
        "loss"               : "fcl",
        "metric"             : "acc",
        "filters"            : [16, 32],
        "n_classes"          : 12,
        "classes"            : [
            "bis_b", "bis_w", "kin_b", "kin_w", "kni_b", "knt_w",
            "paw_b", "paw_w", "que_b", "que_w", "roo_b", "roo_w",
            ],
        "glob_avg_pool"      : True,
        "regularizer"        : 0.001,
        "dropout"            : 0.5,
        "patch_size"         : 160,
        "batch_size"         : 128,
        "augment_balance"    : True,
        },

    }

#%% Function(s) ---------------------------------------------------------------

def get_parameters(dataset):
    if dataset not in params_dataset:
        raise ValueError(
            f"No parameters for dataset '{dataset}', "
            f"expected one of {tuple(params_dataset)}"
            )
    parameters = copy.deepcopy(params_common)
    parameters.update(copy.deepcopy(params_dataset[dataset]))
    return parameters

#%% Execute -------------------------------------------------------------------

if __name__ == "__main__":

    # Initialize --------------------------------------------------------------    

    # Dataset
    # dataset = "em_mito"
    dataset = "fluo_tissue"
    # dataset = "fluo_nuclei_instance"
    # dataset = "fluo_nuclei_semantic"
    # dataset = "sat_roads"
    # dataset = "chess_class"
    
    # Procedure
    train      = True
    predict    = True
    model_path = None # existing model for predict (if train is False)    

    # Load --------------------------------------------------------------------

    # Load data (trn = training, val = prediction)
    X_trn, y_trn = load_data(dataset, split="trn")
    X_val, y_val = load_data(dataset, split="val")
    if X_val is None:
        print(f"no val data for {dataset}, predict on trn data")
        X_val, y_val = X_trn, y_trn

    # Downscale (optional)
    if dataset == "chess_class":
        X_trn = downscale_local_mean(X_trn, (1, 4, 4, 1))
        X_val = downscale_local_mean(X_val, (1, 4, 4, 1))

    # Parameters
    parameters = get_parameters(dataset)
    print(f"dataset : {dataset} ({parameters['model_type']})")

#%% train() -------------------------------------------------------------------

    if train:
        model = Model(parameters=parameters, model_path=None)
        model.train(X_trn, y=y_trn)
        model_path = model.model_path

#%% predict() -----------------------------------------------------------------

    if predict:
        model = Model(parameters=None, model_path=Path(model_path))
        prds = model.predict(
            X_val, patch_overlap=None, batch_size=32, chunk_size=None)

        # Display
        if parameters["model_type"] == "cls":
            y_pred = np.argmax(prds, axis=1)
            print(f"accuracy : {np.mean(y_pred == y_val):.3f}")
        else:
            import napari
            vwr = napari.Viewer()
            if isinstance(X_val, list):
                idx = 0
                vwr.add_image(X_val[idx], name="X_val")
                vwr.add_labels(y_val[idx], name="y_val")
                vwr.add_image(prds[idx], name="prds")
            else:
                vwr.add_image(X_val, name="X_val")
                vwr.add_labels(y_val, name="y_val")
                vwr.add_image(prds, name="prds")
