# SensorField-DAS Data Availability

The approximately 726 MiB HDF5 is available as a [GitHub Release asset](https://github.com/zhuchengyuan517/SensorField-DAS/releases/download/dataset-v1.0/SensorField_DAS_v1.h5).

## Current Status

- Public download: `dataset-v1.0`
- Repository source data: not included
- Private traceability map: not included

The released HDF5 contains source distances and radial labels for 1,470 human activity and 1,957 mechanical excavation records. The 3,427 valid labels comprise 1,381 alarm, 1,289 tracking, and 757 no-threat records.

## Release File

| Field | Value |
| --- | --- |
| Filename | `SensorField_DAS_v1.h5` |
| Records | 13,806 |
| Approximate size | 726 MiB |
| SHA256 | `eedbc160bb5cb7b9ce11af480a2f77c2bcb48a71548f553ffb3c5f777e3a122e` |

## Download

```powershell
gh release download dataset-v1.0 --repo zhuchengyuan517/SensorField-DAS --pattern "SensorField_DAS_v1.h5" --dir data
```

Do not include `private_mapping.csv` in a public release.
