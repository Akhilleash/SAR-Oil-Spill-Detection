# configs/

YAML configuration files. Hyperparameters live here, not in code.
- `data/`: dataset paths, tile size, normalisation (stats from the train split only)
- `model/`: architecture settings (U-Net, ResNet-50)
- `experiment/`: composes data + model + training settings + seed for one run

Files are added in the phase that first needs them.
