# Installation

Ptydy needs Python 3.11 or newer. **Recommended: ptydy with fast-acbf**, which gives you all
three apps (data viewer, fast-acbf and the PtyRAD result inspector) in one install.

::::{tab-set}

:::{tab-item} pip
```sh
conda create -n ptydy python=3.12
conda activate ptydy
pip install "ptydy[acbf]"
```

**NVIDIA GPU:** install the PyTorch build that matches your CUDA version before the last line,
for example:

```sh
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
```
:::

:::{tab-item} conda
The conda-forge packages are being prepared; use pip until they are out.

```sh
conda create -n ptydy -c conda-forge ptydy fast-acbf
conda activate ptydy
```
:::

:::{tab-item} From source
```sh
git clone https://github.com/chiahao3/ptydy.git
cd ptydy
pip install -e ".[acbf]"
```
:::
::::

```{important}
**`ptydy` alone does not include fast-acbf**, because fast-acbf needs PyTorch, a very large
download. `pip install ptydy` gives you the data viewer and the result inspector. You can add
fast-acbf later with `pip install "ptydy[acbf]"`.
```

| Install | Data viewer | Result inspector | fast-acbf (tcBF / acBF) | PyTorch |
|---|:-:|:-:|:-:|:-:|
| `ptydy[acbf]` (recommended) | ✓ | ✓ | ✓ | yes |
| `ptydy` | ✓ | ✓ | – | no |

## Start ptydy

```sh
ptydy                                   # then drop a file on the window
ptydy path/to/scan_x128_y128.raw        # a dataset: the data viewer
ptydy path/to/ptyrad/output/run_folder  # a PtyRAD run: the result inspector
```
