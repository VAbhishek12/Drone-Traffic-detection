# Data

This folder is a placeholder — datasets are not committed here (kept out of the portfolio for size).

## Datasets used by this project

- **JATAYU** (10 classes, ~30,000 images, HBB) — https://github.com/Abhijnan-Maji/JATAYUv1.0-vehicle-detection-UAV-Dataset
  Used by `training/jatayu_benchmark/`
- **DRASHTI-HaOBB** (14 classes, 27,577 images, oriented bounding boxes) — https://zenodo.org/records/18278989 (DOI: 10.5281/zenodo.18278989)
  Used by `training/drashti_obb_benchmark/`

Download and place under `data/<dataset_name>/` locally, then point each track's `data.yaml`/`Data.yaml` `path:` field at it. This folder is gitignored — nothing under it gets committed.
