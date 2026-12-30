# Experiment index

Use the **Table:row** references below to find the [values](PAPER_ALIGNMENT.md) and
[checkpoint paths and hashes](paper_evidence/Index.csv). Rows are numbered from 1
within each table. The same checkpoint can occur in more than one table.

```bash
python scripts/run_experiment.py --list
python scripts/run_experiment.py --dataset visdrone2019 --experiment final_p2_64 --dry-run
```

Remove `--dry-run` only to start training. For [evaluation](PAPER_EVALUATION_FREEZE.md),
use the YAML and matching extracted checkpoint. The six YOLO11s and RT-DETR
rows use the [Table 3 prediction scorer](PAPER_EVALUATION_FREEZE.md#commands)
and do not require a model entry in this repository.

## sard

| Experiment alias | Table:row | YAML | Checkpoint ID |
|---|---|---|---|
| `baseline_deim_s` | 3:3, 4:1, 5:1 | [baseline_deim_s.yml](../configs/experiments/sard/baseline_deim_s.yml) | `SARD_DEIM_BASELINE` |
| `ablation_sdq_only` | 4:2 | [ablation_sdq_only.yml](../configs/experiments/sard/ablation_sdq_only.yml) | `SARD_DSPR_SDQ_Q96` |
| `ablation_sdq_cgrf_no_p2` | 4:3, 6:1 | [ablation_sdq_cgrf_no_p2.yml](../configs/experiments/sard/ablation_sdq_cgrf_no_p2.yml) | `SARD_DSPR_SDQ_CGRF_Q96` |
| `thin_p2_32` | 5:2 | [ablation_p2_32.yml](../configs/experiments/sard/ablation_p2_32.yml) | `SARD_THIN_P2_32` |
| `final_p2_64` | 3:4, 5:3, 6:3 | [drq_detr.yml](../configs/experiments/sard/drq_detr.yml) | `SARD_DRQ_Q64` |
| `ablation_sdq_cgrf_no_p2_p1536` | 6:2 | [ablation_sdq_cgrf_no_p2_p1536.yml](../configs/experiments/sard/ablation_sdq_cgrf_no_p2_p1536.yml) | `SARD_FALSE_P1536_Q96` |
| `final_p2_64_p1536` | 6:5 | [drq_detr_p1536.yml](../configs/experiments/sard/drq_detr_p1536.yml) | `SARD_TRUE_P1536_Q96` |
| `full_p1024_q96` | 4:4, 6:4 | [drq_detr_q96.yml](../configs/experiments/sard/drq_detr_q96.yml) | `SARD_FULL_Q96` |

## seadronessee_odv2

| Experiment alias | Table:row | YAML | Checkpoint ID |
|---|---|---|---|
| `baseline_deim_s` | 3:7, 4:5, 5:4 | [baseline_deim_s.yml](../configs/experiments/seadronessee_odv2/baseline_deim_s.yml) | `SEA_DEIM_BASELINE` |
| `ablation_sdq_only` | 4:6 | [ablation_sdq_only.yml](../configs/experiments/seadronessee_odv2/ablation_sdq_only.yml) | `SEA_DSPR_SDQ_Q96` |
| `ablation_sdq_cgrf_no_p2` | 4:7, 6:6 | [ablation_sdq_cgrf_no_p2.yml](../configs/experiments/seadronessee_odv2/ablation_sdq_cgrf_no_p2.yml) | `SEA_DSPR_SDQ_CGRF_Q96` |
| `thin_p2_32` | 5:5 | [ablation_p2_32.yml](../configs/experiments/seadronessee_odv2/ablation_p2_32.yml) | `SEA_THIN_P2_32` |
| `final_p2_64` | 3:8, 5:6, 6:8 | [drq_detr.yml](../configs/experiments/seadronessee_odv2/drq_detr.yml) | `SEA_DRQ_Q64` |
| `ablation_sdq_cgrf_no_p2_p1536` | 6:7 | [ablation_sdq_cgrf_no_p2_p1536.yml](../configs/experiments/seadronessee_odv2/ablation_sdq_cgrf_no_p2_p1536.yml) | `SEA_FALSE_P1536_Q96` |
| `final_p2_64_p1536` | 6:10 | [drq_detr_p1536.yml](../configs/experiments/seadronessee_odv2/drq_detr_p1536.yml) | `SEA_TRUE_P1536_Q96` |
| `full_p1024_q96` | 4:8, 6:9 | [drq_detr_q96.yml](../configs/experiments/seadronessee_odv2/drq_detr_q96.yml) | `SEA_FULL_Q96` |

## visdrone2019

| Experiment alias | Table:row | YAML | Checkpoint ID |
|---|---|---|---|
| `baseline_deim_s` | 3:11, 4:9, 5:7, 7:1, 8:1 | [baseline_deim_s.yml](../configs/experiments/visdrone2019/baseline_deim_s.yml) | `VIS_DEIM_BASELINE` |
| `ablation_sdq_only` | 4:10 | [ablation_sdq_only.yml](../configs/experiments/visdrone2019/ablation_sdq_only.yml) | `VIS_DSPR_SDQ_Q96` |
| `ablation_sdq_cgrf_no_p2` | 4:11, 6:11 | [ablation_sdq_cgrf_no_p2.yml](../configs/experiments/visdrone2019/ablation_sdq_cgrf_no_p2.yml) | `VIS_DSPR_SDQ_CGRF_Q96` |
| `thin_p2_32` | 5:8 | [ablation_p2_32.yml](../configs/experiments/visdrone2019/ablation_p2_32.yml) | `VIS_THIN_P2_32` |
| `final_p2_64` | 3:12, 5:9, 6:13, 7:4, 8:2 | [drq_detr.yml](../configs/experiments/visdrone2019/drq_detr.yml) | `VIS_DRQ_Q64` |
| `ablation_sdq_cgrf_no_p2_p1536` | 6:12 | [ablation_sdq_cgrf_no_p2_p1536.yml](../configs/experiments/visdrone2019/ablation_sdq_cgrf_no_p2_p1536.yml) | `VIS_FALSE_P1536_Q96` |
| `final_p2_64_p1536` | 6:15 | [drq_detr_p1536.yml](../configs/experiments/visdrone2019/drq_detr_p1536.yml) | `VIS_TRUE_P1536_Q96` |
| `p2_access_thin_p2_only` | 7:2 | [causal_p2/thin_p2_only_seed0.yml](../configs/experiments/visdrone2019/causal_p2/thin_p2_only_seed0.yml) | `VIS_THIN_P2_ONLY` |
| `p2_access_p2` | 7:3 | [causal_p2/fpn_pan_p2_seed0.yml](../configs/experiments/visdrone2019/causal_p2/fpn_pan_p2_seed0.yml) | `VIS_FPN_PAN_P2` |
| `full_p1024_q96` | 4:12, 6:14 | [drq_detr_q96.yml](../configs/experiments/visdrone2019/drq_detr_q96.yml) | `VIS_FULL_Q96` |

The main model uses P1024-Q64 with Thin-P2-64. The staged model in Table 4
uses P1024-Q96. Both widths in Table 5 use P1024-Q64. For Table 6, read
the Thin-P2 flag, candidate count and query quota together.
