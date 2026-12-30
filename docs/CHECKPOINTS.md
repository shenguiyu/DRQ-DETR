# Zenodo 2.0 files

Download the files for your task from [Zenodo, DOI 10.5281/zenodo.25664187](https://doi.org/10.5281/zenodo.25664187).
Save the ZIPs as supplied under `artifacts/`. Use the [index](paper_evidence/Index.csv)
to look up the archive, relative path and SHA-256 for a given table and row.

| Archive | Contents |
|---|---|
| `01_Results_and_Configurations.zip` | Index, model configurations, Tables 1–8, metrics and figure data |
| `02_SARD_Checkpoints.zip` | SARD weights |
| `03_SeaDronesSee_Checkpoints.zip` | SeaDronesSee-ODv2 weights |
| `04_VisDrone2019_Checkpoints.zip` | VisDrone2019 weights |
| `05_Table3_Predictions.zip` | Per-image detections for all 12 Table 3 rows |

For [scoring and verification](PAPER_EVALUATION_FREEZE.md#commands), leave ZIPs intact.
For new inference, extract the selected weights under the same root, for example:

```bash
python -m zipfile -e artifacts/04_VisDrone2019_Checkpoints.zip artifacts
```

Preserve the `checkpoints/<dataset>/<experiment>/<file>` paths. Do not unpack the
configurations over the repository. All 26 DEIM and DRQ-DETR experiment entries are
included in the [model map](EXPERIMENTS.md). Use each experiment's own weights;
the VisDrone2019 DEIM baseline uses `best.pth`. The YOLO11s and RT-DETR rows
use external frameworks; their Table 3 detections can be scored with archive 05.
