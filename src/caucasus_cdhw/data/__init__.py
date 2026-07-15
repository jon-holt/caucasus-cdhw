"""Data acquisition and preparation.

Two interchangeable acquisition paths, selected by ``data.mode`` in the config:

* ``synthetic`` — :func:`caucasus_cdhw.data.synthetic.generate_synthetic_dataset`
  builds a small, physically-structured dataset locally (no downloads), so the
  whole pipeline runs end-to-end and the SHAP physical-validation tests have a
  known coupling signal to recover.
* ``cds`` — :mod:`caucasus_cdhw.data.cds_download` retrieves real ERA5/ERA5-Land
  from the Copernicus Climate Data Store.

Both paths converge on a single chunked Zarr store (:mod:`zarr_store`) on the
0.1° ERA5-Land grid, after regridding (:mod:`regrid`), masking and sub-region
assignment (:mod:`subregions`).
"""

from caucasus_cdhw.data.synthetic import generate_synthetic_dataset, build_static_fields
from caucasus_cdhw.data import zarr_store, regrid, subregions, cds_download

__all__ = [
    "generate_synthetic_dataset",
    "build_static_fields",
    "zarr_store",
    "regrid",
    "subregions",
    "cds_download",
]
