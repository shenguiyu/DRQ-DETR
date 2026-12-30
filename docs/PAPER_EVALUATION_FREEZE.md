# Evaluation by paper table

Run commands from the repository root. Place the [Zenodo 2.0 archives](https://doi.org/10.5281/zenodo.25664187)
under `artifacts/` or substitute your own directory. The checks accept ZIPs,
a common extraction root, or a separate directory named after each ZIP stem.
Use one copy of each file: extracted files take precedence.

## Commands

### Table 3: recompute scores from detections

Install `pycocotools` and use archives 01 and 05 with [COCO annotations](DATASETS.md).
No image files or model weights are needed. Run the datasets individually or
combine their flags.

```bash
python -m pip install pycocotools==2.0.10
python scripts/score_table3.py --root artifacts --sard data/sard/annotations/instances_test.json
python scripts/score_table3.py --root artifacts --sea data/seadronessee_odv2/annotations/instances_val.json
python scripts/score_table3.py --root artifacts --visdrone data/visdrone2019/annotations/test.json
```

Each command checks four detectors and seven metrics per detector. The script
checks the prediction and annotation hashes, image IDs, filenames and coverage.
It converts absolute XYXY boxes to COCO XYWH, excludes the ignored SeaDronesSee
category 0 and evaluates COCO bbox with maxDets = [1, 10, 100]. AP, AP50, AP75,
APs, APm, APl and AR@100 are multiplied by 100 and rounded to two decimals.
A mismatch returns a nonzero exit status.

If you have independently checked that your annotation file differs only in
serialization, `--allow-annotation-mismatch` permits a different annotation
hash with a warning. It does not bypass prediction hashes or metric checks.

### Tables 3–8: verify the archive

```bash
python scripts/verify_archive.py --root artifacts
python scripts/verify_archive.py --root artifacts --table 4
python scripts/verify_archive.py --root artifacts --files
```

The first command needs only archive 01 and Python. It verifies the
[54-row index](paper_evidence/Index.csv), configuration files and table entries.
Use `--table` with 3, 4, 5, 6, 7 or 8 to show one table. The last command also
reads archives 02–05 and checks all 32 checkpoints and 12 prediction files by SHA-256.

For Table 3 the source is `results/Table_3_COCO.csv`; for Tables 4–8 the source
is `results/Tables_4_to_8.csv`. Match by **table and row**, not just by dataset and
model: SeaDronesSee-ODv2 uses validation images in both the detector comparison
and the validation experiments. The archive check rounds the full-precision
metrics and parameter counts to the precision shown in the paper. GFLOPs and timing values are
checked against the table records, not remeasured by this command.

## Checkpoint inference

For new predictions, install the [model dependencies](../README.md#training-and-inference-setup)
and extract the [checkpoint archive](CHECKPOINTS.md) under `artifacts/`.
Use the configuration and checkpoint in the same [index](paper_evidence/Index.csv)
row. Example for the main model on VisDrone2019 validation:

```bash
python scripts/paper_evaluate.py infer --config configs/experiments/visdrone2019/drq_detr.yml --checkpoint artifacts/checkpoints/VisDrone2019/VIS_DRQ_Q64/best_stg2.pth --annotation data/visdrone2019/annotations/instances_val.json --images data/visdrone2019/val/images --output-dir outputs/vis_q64
```

This runs test-only inference (EMA, deploy, FP32, 640 × 640, seed 0). Use a
new output directory for each run. For directory `X`, the adapter writes
`X/metrics.json`, `X/invocation.json` and `X/native_eval.log`. The native solver
writes `X_eval/pred.json`. Inference evaluates the newly produced detections;
use the archive commands above to check the reported values.

To score the new COCO detection list independently:

```bash
python scripts/paper_evaluate.py score --annotation data/visdrone2019/annotations/instances_val.json --prediction outputs/vis_q64_eval/pred.json --output outputs/vis_q64/rescored.json
```

[Table 8 timing procedure](../scripts/README_fps_benchmark.md)
