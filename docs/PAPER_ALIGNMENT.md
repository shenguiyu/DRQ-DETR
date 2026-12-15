# DRQ-DETR Paper Alignment

The [result ledger](paper_evidence/official_results.json) records the
evaluation splits and hashes for the final Q64 model and the DEIM baseline.
The [experiment index](EXPERIMENTS.md) maps the other runs to their YAML files.

## Validation Results

| Dataset | AP50 | AP |
|---|---:|---:|
| SARD | 92.34 | 62.21 |
| SeaDronesSee-ODv2 | 84.63 | 52.65 |
| VisDrone2019 | 46.85 | 29.14 |

## Final Paper Results

| Dataset | Table 3 evaluation split | AP | AP50 |
|---|---|---:|---:|
| SARD | test | 61.27 | 91.46 |
| SeaDronesSee-ODv2 | validation | 52.65 | 84.63 |
| VisDrone2019 | test-dev | 22.71 | 38.48 |

Table 3 uses the same checkpoints as the validation summary, but different
splits for SARD and VisDrone2019. The Q96 ablation in Table 4 is a separate
configuration. For the VisDrone2019 FPN/PAN-P2 comparison in Table 7, use
the [historical 256-channel model](EXPERIMENTS.md#p2-access-strategy-controls)
and its [archived checkpoint](CHECKPOINTS.md#table-7-visdrone2019).
The trainable count is 11,690,131 (11.690 M), not the fused parameter count
printed by the runtime profiler.

## Final Model

| Item | Fixed value |
|---|---:|
| Baseline family | DEIM |
| Backbone | HGNetV2 |
| Input size | 640 x 640 |
| Total decoder queries | 300 |
| Detail queries | 64 |
| Standard queries | 236 |
| SDQ first-stage candidates | 1024 |
| SDQ final detail-query quota | 64 |
| Thin P2 width | 64 channels |
| Decoder hidden dimension | 256 |
| Decoder layers | 3 |
| Decoder value levels | 4 |
| Decoder value strides | 4 / 8 / 16 / 32 |
| DSPR semantic weight | 0.20 |
| CGRF P3/P4 sharing | non-shared independent instances |

## Query Flow

```text
DSPR proxy
-> detached feature-energy ranking
-> Top-1024 proxy candidates
-> shared classification scoring
-> Top-64 detail queries

Top-64 detail queries + Top-236 standard multi-scale queries
-> 300 total decoder queries
```

## Decoder Values

```text
V2 / V3 / V4 / V5
stride 4 / 8 / 16 / 32
```

The final architecture file contains `[4, 4, 8, 16, 32]` at the decoder input.
The first stride-4 feature is the DSPR proxy used by SDQ; the remaining four
features are decoder values.

## Efficiency

| Item | Paper value |
|---|---:|
| Hardware | NVIDIA GeForce RTX 4060 Ti |
| Input | 640 x 640 |
| Batch size | 1 |
| Precision | FP32 |
| Warmup | 30 iterations |
| Timed iterations | 100 |
| Scope | model forward only |

Paper efficiency comparison on VisDrone2019 controlled validation:

| Method | AP50 | AP | APs | Params (M) | GFLOPs | Latency (ms) | FPS |
|---|---:|---:|---:|---:|---:|---:|---:|
| DEIM | 37.35 | 22.07 | 15.12 | 10.232 | 24.86 | 17.30 | 57.81 |
| DRQ-DETR | 46.85 | 29.14 | 21.32 | 12.008 | 54.23 | 35.58 | 28.10 |

## Source Paths

| Component | Repository path |
|---|---|
| DSPR | `engine/extre_module/custom_nn/neck/DSPR.py` |
| CGRF | `engine/extre_module/custom_nn/neck/DSPR.py` |
| SDQ | `engine/deim/dfine_decoder.py` |
| Final model graph | `configs/models/drq_detr_p2_64.yml` |
| Final experiment entries | `configs/experiments/*/drq_detr.yml` |
| Table 7 FPN/PAN-P2 | `configs/experiments/visdrone2019/causal_p2/fpn_pan_p2_seed0.yml` |
| Paper evaluation | `scripts/paper_evaluate.py` |
| FPS benchmark | `scripts/benchmark_fps.py` |
