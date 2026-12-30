# Reproduction guide

| Task | Required files | Instructions |
|---|---|---|
| Inspect datasets and settings | 01: Tables 1–2 | [Dataset layout](DATASETS.md) |
| Score Table 3 | 01, 05, matching COCO annotations | [CPU rescoring](PAPER_EVALUATION_FREEZE.md#commands) |
| Check Tables 4–8 | 01: validation metrics, profiles and timing records | [Archive checks](PAPER_EVALUATION_FREEZE.md#commands) |
| Run an inference experiment | Dataset checkpoint archive, images and annotations | [Model inference](PAPER_EVALUATION_FREEZE.md#checkpoint-inference) |
| Time Table 8 models | 04: VisDrone2019 weights, CUDA GPU | [Forward timing](../scripts/README_fps_benchmark.md) |

Download: [Zenodo 2.0](https://doi.org/10.5281/zenodo.25664187). [File list](CHECKPOINTS.md) · [Experiment map](EXPERIMENTS.md).

## Training settings

The main DRQ-DETR experiments use seed 0, a total batch size of 12, AdamW,
132 epochs and no external pretrained weights. The last 12 epochs use a fixed
640 × 640 input. Evaluation uses EMA weights. Table 4 compares staged configurations.

| Training configuration | Classification loss | Warm-up iterations | MixUp probability |
|---|---|---:|---:|
| [DEIM-S on SARD and SeaDronesSee-ODv2](../configs/experiments/_baseline132_common.yml) | VFL | 500 | 0 |
| [DEIM-S on VisDrone2019 and DRQ-DETR variants](../configs/experiments/_fair132_common.yml) | MAL | 2000 | 0.5 |

Use the dataset-specific YAML under `configs/experiments/` to resolve all settings.
The [base training config](../configs/base/deim.yml) supplies the MAL and augmentation defaults for the second row.

## Configuration checks

```bash
python scripts/check_configs.py
python scripts/check_configs.py --build-model
```

The second command builds the models and prints trainable parameter counts
before fusion. Divide by one million and round to three decimal places for
Tables 5 and 7. The Table 7 FPN/PAN-P2 model has 11,690,131 trainable parameters.
