# Paper results

[Zenodo 2.0](https://doi.org/10.5281/zenodo.25664187) · [CSV index](paper_evidence/Index.csv) · [JSON results](paper_evidence/official_results.json) · [Commands](PAPER_EVALUATION_FREEZE.md)

AP and AR are percentages. The row order matches the paper. Use the table number and row number together to look up a checkpoint in the index.

## Table 3. Detector comparison

Scored from the per-image predictions in archive 05.

| Split | Dataset | Method | AP | AP50 | AP75 | APs | APm | APl | AR@100 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| test | SARD | YOLO11s | 61.33 | 92.88 | 69.47 | 32.08 | 64.20 | 74.80 | 67.83 |
| test | SARD | RT-DETR | 60.12 | 92.17 | 67.24 | 32.97 | 61.89 | 76.84 | 70.49 |
| test | SARD | DEIM | 57.22 | 88.75 | 64.97 | 31.84 | 59.27 | 72.88 | 72.66 |
| test | SARD | DRQ-DETR | 61.53 | 91.44 | 71.38 | 36.12 | 64.12 | 75.13 | 73.98 |
| validation | SeaDronesSee-ODv2 | YOLO11s | 40.29 | 68.73 | 40.18 | 27.78 | 44.77 | 61.58 | 46.12 |
| validation | SeaDronesSee-ODv2 | RT-DETR | 42.72 | 79.58 | 39.29 | 36.12 | 45.47 | 58.27 | 54.78 |
| validation | SeaDronesSee-ODv2 | DEIM | 48.86 | 82.41 | 49.36 | 45.84 | 50.00 | 64.63 | 63.58 |
| validation | SeaDronesSee-ODv2 | DRQ-DETR | 52.71 | 84.58 | 53.84 | 48.59 | 51.30 | 68.26 | 66.85 |
| test-dev | VisDrone2019 | YOLO11s | 15.11 | 26.50 | 15.22 | 6.70 | 23.84 | 33.29 | 24.06 |
| test-dev | VisDrone2019 | RT-DETR | 15.74 | 28.36 | 15.40 | 8.33 | 23.23 | 35.67 | 31.16 |
| test-dev | VisDrone2019 | DEIM | 17.64 | 30.54 | 17.95 | 9.94 | 25.38 | 32.93 | 33.92 |
| test-dev | VisDrone2019 | DRQ-DETR | 22.65 | 38.37 | 23.14 | 14.06 | 31.77 | 40.98 | 39.19 |

## Table 4. Staged ablation

Validation. All stages with SDQ use 1024 candidates and 96 detail queries.

| Dataset | Configuration | AP | AP50 | AP75 | APs | AR@100 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| SARD | DEIM | 58.44 | 89.94 | 65.96 | 28.77 | 73.16 |
| SARD | +DSPR+SDQ | 52.76 | 86.05 | 58.59 | 27.23 | 67.56 |
| SARD | +DSPR+SDQ+CGRF | 60.56 | 91.15 | 69.06 | 30.64 | 73.68 |
| SARD | +DSPR+SDQ+CGRF+Thin-P2 | 62.03 | 91.55 | 72.15 | 33.03 | 74.01 |
| SeaDronesSee-ODv2 | DEIM | 48.84 | 82.30 | 49.24 | 46.97 | 63.53 |
| SeaDronesSee-ODv2 | +DSPR+SDQ | 51.50 | 83.69 | 52.80 | 44.79 | 66.35 |
| SeaDronesSee-ODv2 | +DSPR+SDQ+CGRF | 50.99 | 82.55 | 52.19 | 46.42 | 64.76 |
| SeaDronesSee-ODv2 | +DSPR+SDQ+CGRF+Thin-P2 | 53.65 | 85.83 | 55.48 | 49.85 | 68.65 |
| VisDrone2019 | DEIM | 22.07 | 37.35 | 22.14 | 15.12 | 37.67 |
| VisDrone2019 | +DSPR+SDQ | 23.12 | 38.57 | 23.40 | 15.97 | 38.03 |
| VisDrone2019 | +DSPR+SDQ+CGRF | 23.09 | 38.54 | 23.47 | 15.96 | 37.99 |
| VisDrone2019 | +DSPR+SDQ+CGRF+Thin-P2 | 29.05 | 46.72 | 30.19 | 21.47 | 44.33 |

## Table 5. Thin-P2 width

Validation. Both widths use 1024 candidates and 64 detail queries. Thin-P2-64 is the main model.

| Dataset | Configuration | AP | AP50 | APs | Params (M) | GFLOPs |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| SARD | DEIM | 58.44 | 89.94 | 28.77 | 10.220 | 24.82 |
| SARD | Thin-P2-32 | 53.60 | 87.18 | 25.23 | 11.914 | 50.26 |
| SARD | Thin-P2-64 | 62.21 | 92.34 | 33.29 | 11.997 | 54.07 |
| SeaDronesSee-ODv2 | DEIM | 48.84 | 82.30 | 46.97 | 10.227 | 24.84 |
| SeaDronesSee-ODv2 | Thin-P2-32 | 52.77 | 84.65 | 49.40 | 11.921 | 50.35 |
| SeaDronesSee-ODv2 | Thin-P2-64 | 52.65 | 84.63 | 48.42 | 12.003 | 54.16 |
| VisDrone2019 | DEIM | 22.07 | 37.35 | 15.12 | 10.232 | 24.86 |
| VisDrone2019 | Thin-P2-32 | 27.12 | 43.93 | 19.77 | 11.926 | 50.42 |
| VisDrone2019 | Thin-P2-64 | 29.14 | 46.85 | 21.32 | 12.008 | 54.23 |

## Table 6. SDQ candidate pool and query quota

Validation. The query budget is fixed at 300.

| Dataset | Thin-P2 | pre_top | query_top | AP | AP50 | AP75 | APs |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SARD | Off | 1024 | 96 | 60.56 | 91.15 | 69.06 | 30.64 |
| SARD | Off | 1536 | 96 | 61.47 | 92.90 | 70.55 | 32.75 |
| SARD | On | 1024 | 64 | 62.21 | 92.34 | 70.89 | 33.29 |
| SARD | On | 1024 | 96 | 62.03 | 91.55 | 72.15 | 33.03 |
| SARD | On | 1536 | 96 | 61.77 | 92.50 | 71.29 | 32.85 |
| SeaDronesSee-ODv2 | Off | 1024 | 96 | 50.99 | 82.55 | 52.19 | 46.42 |
| SeaDronesSee-ODv2 | Off | 1536 | 96 | 50.37 | 83.11 | 51.50 | 45.58 |
| SeaDronesSee-ODv2 | On | 1024 | 64 | 52.65 | 84.63 | 53.96 | 48.42 |
| SeaDronesSee-ODv2 | On | 1024 | 96 | 53.65 | 85.83 | 55.48 | 49.85 |
| SeaDronesSee-ODv2 | On | 1536 | 96 | 52.39 | 83.82 | 53.45 | 46.39 |
| VisDrone2019 | Off | 1024 | 96 | 23.09 | 38.54 | 23.47 | 15.96 |
| VisDrone2019 | Off | 1536 | 96 | 24.76 | 41.07 | 25.34 | 17.45 |
| VisDrone2019 | On | 1024 | 64 | 29.14 | 46.85 | 30.49 | 21.32 |
| VisDrone2019 | On | 1024 | 96 | 29.05 | 46.72 | 30.19 | 21.47 |
| VisDrone2019 | On | 1536 | 96 | 27.61 | 44.59 | 28.63 | 20.28 |

## Table 7. High-resolution feature access

VisDrone2019 validation. Parameter counts are measured before layer fusion.

| Dataset | Method | AP | AP50 | AP75 | APs | APm | APl | Params (M) | GFLOPs |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| VisDrone2019 | DEIM | 22.07 | 37.35 | 22.14 | 15.12 | 30.66 | 34.91 | 10.232 | 24.86 |
| VisDrone2019 | + Thin-P2-only | 25.86 | 42.13 | 26.68 | 18.35 | 34.96 | 39.49 | 11.093 | 42.96 |
| VisDrone2019 | + FPN/PAN-P2 | 26.87 | 43.59 | 27.62 | 19.90 | 35.42 | 40.59 | 11.690 | 72.89 |
| VisDrone2019 | DRQ-DETR | 29.14 | 46.85 | 30.49 | 21.32 | 39.14 | 43.29 | 12.008 | 54.23 |

## Table 8. Forward-pass efficiency

VisDrone2019 validation accuracy; forward pass on an RTX 4060 Ti, FP32, batch size 1.

| Dataset | Method | AP | AP50 | APs | Params (M) | GFLOPs | Latency (ms) | FPS |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| VisDrone2019 | DEIM | 22.07 | 37.35 | 15.12 | 10.232 | 24.86 | 17.30 | 57.81 |
| VisDrone2019 | DRQ-DETR | 29.14 | 46.85 | 21.32 | 12.008 | 54.23 | 35.58 | 28.10 |
