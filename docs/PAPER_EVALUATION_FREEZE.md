# Frozen paper evaluation protocol — 14 October 2026

The sole official DEIM/DRQ-DETR paper evaluation entry is
`python scripts/paper_evaluate.py infer`. It delegates to `train.py --test-only`,
`DetSolver.val()`, the EMA checkpoint and `deploy()`, then scores the saved
`pred.json` using COCO bbox AP with maxDets 1/10/100. It does not train or modify
model implementation. Do not silently substitute a historical eager export,
add a score cutoff, clip boxes, remap classes, or select a different checkpoint.

## Commands

Run from the repository root after installing the dependencies. Choose one
of the following ways to supply paths; no author's local directories are needed.

**Local defaults.** In your own copy of `scripts/paper_evaluate.py`, fill in
the empty strings in `INFER_PATHS`. Do not commit private paths.

| Key | What to supply |
|---|---|
| `config` | Experiment entry under `configs/experiments/`, not the model graph |
| `checkpoint` | Matching `best_stg2.pth` |
| `annotation` | COCO JSON for the intended split |
| `images` | Directory containing the images listed by that JSON |
| `output_dir` | New or empty directory dedicated to this evaluation |

```bash
python scripts/paper_evaluate.py infer
```

**Command line.** Flags take precedence over local defaults. Replace every
angle-bracketed field. This example checks the [Table 7 checkpoint](CHECKPOINTS.md#table-7-visdrone2019)
on VisDrone2019 validation without editing the script:

```bash
python scripts/paper_evaluate.py infer --config configs/experiments/visdrone2019/causal_p2/fpn_pan_p2_seed0.yml --checkpoint "<best_stg2.pth>" --annotation "<validation-json>" --images "<validation-images>" --output-dir "<new-output-directory>"
```

For the official Q64 runs, change `--config` to the corresponding entry and
supply its own checkpoint, matching annotation/images and a separate output:

- `configs/experiments/sard/drq_detr.yml`
- `configs/experiments/seadronessee_odv2/drq_detr.yml`
- `configs/experiments/visdrone2019/drq_detr.yml`

Relative paths start at your working directory. For an output directory `X`,
the adapter writes `X/invocation.json`, `X/native_eval.log` and, on success,
`X/official_metrics.json`. The native solver writes `X_eval/pred.json`.
The adapter also accepts a sole `X/pred.json` from other compatible checkouts.
Neither directory may contain prior results. No training annotations are needed.
The recorded command and local paths are for your own audit; redact private
directories before sharing logs.

With the repository's VisDrone2019 entries and the paper annotations (IDs
0–9), the adapter disables the COCO ID shift before inference. Historical
one-based exports (1–10) retain the YAML setting. Check the [class order](DATASETS.md#visdrone2019)
before evaluation. The scorer never changes IDs in an existing prediction file.
The frozen ledger records the original adapter hash; each new invocation
records the hash of the script actually used.

For DEIM, substitute `baseline_deim_s.yml` and the matching baseline checkpoint.
For Table 3, SARD uses `instances_test.json`/test images and VisDrone2019 uses
the annotated test-dev JSON/images. SeaDronesSee-ODv2 remains validation.
Validation and final-split metrics are listed separately in
`docs/paper_evidence/official_results.json` together with exact hashes.

To independently check a saved native prediction without loading PyTorch:

```bash
python scripts/paper_evaluate.py score --annotation "<same-annotation-json>" --prediction "<saved-pred.json>" --output "<new-metrics.json>"
```

The score command fills omitted `iscrowd=0` and bbox area only in memory;
ignored category names are excluded from foreground evaluation. Annotation
files are never rewritten. No detections are dropped by confidence.

## Configuration and historical experiments

- Official DRQ-DETR: Thin-P2-64, candidate pool 1024, detail queries 64, total
  queries 300. Table 4 is a staged system ablation at Q96, not the official Q64
  configuration and not a separate causal estimate of DSPR and SDQ.
- Historical Thin-P2-32 checkpoints use Q64. The public architecture
  `configs/models/drq_detr_thinp2_32.yml` is corrected to Q64 accordingly.
- Historical ablation/sensitivity rows are retained from full-precision
  training-validation logs, which use an unfused validation graph. They are
  tagged as historical evidence, not claimed to have been rerun with the frozen
  deploy entry. Future reevaluation must use the entry above and preserve outputs.
- Thin-P2-32 archived deployment profiles: SARD 50.2563, SeaDronesSee-ODv2
  50.3468, VisDrone2019 50.4191 GFLOPs at 640 x 640. These are audited archived
  measurements, not new profiling runs. Do not report a common 50.64 GFLOPs.

## FPS scope and remaining evidence gap

The original Table 8 figures are forward-only on RTX 4060 Ti, FP32, batch 1,
640 x 640, 30 warm-ups, 100 measured iterations, on the unfused eval graph.
They must not be compared with the native evaluator's batched
inference-plus-postprocess FPS or described as validated onboard real-time speed.
The original per-iteration timing samples were not preserved: do not manufacture
them or attach new benchmark metadata to old measurements.

`scripts/benchmark_fps.py --no-postprocess` now retains timing samples,
standard deviation and config/checkpoint hashes for future reruns. Such reruns
are separate measurements, not replacements for missing historical samples.

GitHub hosts code and small evidence files without a Baidu account requirement.
Large checkpoint files remain in the existing Baidu mirror. An internationally
accessible large-file mirror is still needed; no uncreated Zenodo/Hugging Face
deposit is claimed.
