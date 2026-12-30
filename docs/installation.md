# Installation

Ptydy needs Python 3.10 or newer. A fresh environment is recommended:

```sh
conda create -n ptydy python=3.12
conda activate ptydy
```

::::{tab-set}

:::{tab-item} Everything
For GPU reconstructions, install the PyTorch build that matches your CUDA version **first**:

```sh
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
pip install "ptydy[all]"
```
:::

:::{tab-item} Browser and inspector only
No PyTorch, a small download:

```sh
pip install ptydy
```
:::

:::{tab-item} From source
```sh
git clone https://github.com/chiahao3/ptydy.git
cd ptydy
pip install -e ".[all]"
```
:::
::::

| Extra | Adds |
|---|---|
| `acbf` | fast-acbf reconstructions (PyTorch) |
| `zarr` | Zarr stores |
| `rsciio` | DigitalMicrograph, Medipix and other formats, through RosettaSciIO |
| `all` | all of the above |

## Start ptydy

```sh
ptydy                                   # then drop a file on the window
ptydy path/to/scan_x128_y128.raw        # a dataset: the data viewer
ptydy path/to/ptyrad/output/run_folder  # a PtyRAD run: the result inspector
```
