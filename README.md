# DRQ-DETR

**High-Resolution Detail Routing and Query Allocation for Small Object Detection in UAV Imagery**

DRQ-DETR builds on DEIM-S. A semantic gate filters shallow detail before it reaches
deeper features. Sparse detail query selection reserves 64 of the 300 queries for
locations on a high-resolution proxy. A separate Thin-P2 path preserves the full
stride-4 grid for all queries to sample during box refinement.

[Zenodo 2.0: models and results](https://doi.org/10.5281/zenodo.25664187) · [Evaluation commands](docs/PAPER_EVALUATION_FREEZE.md) · [Experiments](docs/EXPERIMENTS.md) · [Tables 3–8](docs/PAPER_ALIGNMENT.md)

![DRQ-DETR architecture](assets/figures/fig1_overall_architecture.png)

## Validation results

AP and AP50 in percent for the main model (Thin-P2-64, 1024 candidates, 64 detail queries) and DEIM-S, from Table 5.

| Dataset | DEIM AP50 | DRQ-DETR AP50 | DEIM AP | DRQ-DETR AP |
|---|---:|---:|---:|---:|
| VisDrone2019 | 37.35 | 46.85 | 22.07 | 29.14 |
| SeaDronesSee-ODv2 | 82.30 | 84.63 | 48.84 | 52.65 |
| SARD | 89.94 | 92.34 | 58.44 | 62.21 |

## Detector comparison (Table 3)

COCO bounding-box metrics (%) computed from the per-image predictions in archive 05.
Use the split in each row. The [table index](docs/paper_evidence/Index.csv)
identifies each prediction file and checkpoint.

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

## Check the results

Run from the repository root. Download the numbered ZIP files from
[Zenodo](https://doi.org/10.5281/zenodo.25664187) into `artifacts/`. Keep their original names.

- **01 only:** check Tables 3–8 against archived metrics and configurations (standard Python).
- **01 + 05:** recompute Table 3 with the corresponding COCO annotations. No GPU or training required.
- **01–05:** add `--files` to check all checkpoint and prediction hashes.

```bash
python scripts/verify_archive.py --root artifacts
python -m pip install pycocotools==2.0.10
python scripts/score_table3.py --root artifacts --sard data/sard/annotations/instances_test.json --sea data/seadronessee_odv2/annotations/instances_val.json --visdrone data/visdrone2019/annotations/test.json
```

You may pass just one dataset flag. See [annotation conventions](docs/DATASETS.md)
and [download and extraction instructions](docs/CHECKPOINTS.md). To run a model
on images, follow [checkpoint inference](docs/PAPER_EVALUATION_FREEZE.md#checkpoint-inference).

## Training and inference setup

Use Python 3.10 and a compatible PyTorch/torchvision pair. Example for CUDA 12.1:

```bash
git clone https://github.com/shenguiyu/DRQ-DETR.git
cd DRQ-DETR
python -m pip install torch==2.3.0 torchvision==0.18.0 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
python scripts/check_configs.py
python scripts/run_experiment.py --list
```

After [preparing the datasets](docs/DATASETS.md), train the main model on the desired dataset:

```bash
python scripts/run_experiment.py --dataset sard --experiment final_p2_64 --seed 0
python scripts/run_experiment.py --dataset seadronessee_odv2 --experiment final_p2_64 --seed 0
python scripts/run_experiment.py --dataset visdrone2019 --experiment final_p2_64 --seed 0
```

See [training settings](docs/REPRODUCIBILITY.md), the [configuration map](configs/README.md)
and the [forward-only benchmark](scripts/README_fps_benchmark.md).

## Architecture

The paper name **DRQ-DETR** refers to the fixed public configuration below.

| Item | Setting |
|---|---:|
| Baseline family | DEIM |
| Backbone | HGNetV2 |
| Input size | 640 x 640 |
| Decoder hidden dimension | 256 |
| Decoder layers | 3 |
| Total decoder queries | 300 |
| SDQ first-stage candidates | 1024 |
| SDQ detail queries | 64 |
| Standard multi-scale queries | 236 |
| Thin P2 width | 64 channels |
| Decoder value levels | 4 |
| Decoder value strides | 4 / 8 / 16 / 32 |
| DSPR semantic weight | 0.20 |
| CGRF instances | independent P3 and P4 modules |

The final architecture file contains decoder strides `[4, 4, 8, 16, 32]`. The
first stride-4 entry is the DSPR proxy used by SDQ. The remaining entries are
the four decoder value levels: Thin P2, P3, P4, and P5.

## Paper-to-Code Mapping

| Paper component | Implementation |
|---|---|
| Final model graph | `configs/models/drq_detr_p2_64.yml` |
| Final SARD entry | `configs/experiments/sard/drq_detr.yml` |
| Final SeaDronesSee-ODv2 entry | `configs/experiments/seadronessee_odv2/drq_detr.yml` |
| Final VisDrone2019 entry | `configs/experiments/visdrone2019/drq_detr.yml` |
| DSPR | `engine/extre_module/custom_nn/neck/DSPR.py` |
| CGRF | `engine/extre_module/custom_nn/neck/DSPR.py` |
| SDQ two-stage query selection | `engine/deim/dfine_decoder.py` |
| Thin P2 value path | `configs/models/drq_detr_p2_64.yml` |
| Experiment manifest | `scripts/experiments.json` |
| FPS benchmark script | `scripts/benchmark_fps.py` |

## License

This repository follows the license terms in [`LICENSE`](LICENSE). Third-party
credits and inherited notices are retained in [`NOTICE`](NOTICE).

## Acknowledgements

The codebase is derived from the DEIM / D-FINE / RT-DETR family of open-source
detectors. Please also follow the license requirements of the upstream projects
when redistributing or modifying this repository.

## Citation

If you find DRQ-DETR useful in your research, please cite this repository:

```bibtex
@software{drqdetr2026,
  author  = {{shenguiyu}},
  title   = {DRQ-DETR: High-Resolution Detail Routing and Query Allocation for Small Object Detection in UAV Imagery},
  year    = {2026},
  url     = {https://github.com/shenguiyu/DRQ-DETR}
}
