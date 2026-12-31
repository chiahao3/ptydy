# Python API

The readers and the exporter work in scripts and notebooks, without the interface:

```python
from ptydy.io import open_datacube

dc = open_datacube("scan_x128_y128.raw")      # dc.data[scan_y, scan_x, det_y, det_x]
dc = open_datacube("data.mat", dataset="/dp", scan_shape=(64, 64))
```

## Reading and writing

```{eval-rst}
.. autofunction:: ptydy.io.open_datacube
.. autoclass:: ptydy.io.ReadOptions
   :members:
.. autofunction:: ptydy.io.save_datacube
.. autoclass:: ptydy.io.ExportOptions
   :members:
```

## Data

```{eval-rst}
.. autoclass:: ptydy.core.datacube.DataCube
   :members:
.. autoclass:: ptydy.core.datacube.Calibration
   :members:
```
