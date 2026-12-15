# Checkpoint Guide

## Recommended Reviewer Package

Use the following portable layout:

```text
checkpoints/
|-- sard/
|   `-- drq_detr/best_stg2.pth
|-- seadronessee_odv2/
|   `-- drq_detr/best_stg2.pth
`-- visdrone2019/
    `-- drq_detr/best_stg2.pth
```

For every shared experiment package, also retain:

```text
args.json
log.txt
eval.pth or evaluation summary
best_stg1.pth
best_stg2.pth
```

## Table 7: VisDrone2019

From [Zenodo](https://doi.org/10.5281/zenodo.23663408), extract
`04_DRQ-DETR_Checkpoints_VisDrone2019_v1.0.zip`.
Under `experiments/VisDrone2019/VIS_FPN_PAN_P2/` use:

- `best_stg2.pth` for the 256-channel FPN/PAN-P2 control;
- `deims_p2_arch.yml` to compare the architecture with the [public graph](../configs/models/causal_p2/deim_s_p2_reference.yml);
- `eval_result.txt` to check the archived validation result.

Checkpoint SHA-256: `c0afc3ee0c97a3df5017123b9203f607f2e4a4b745fc530817fa3e4a40d26617`.
The [experiment entry](../configs/experiments/visdrone2019/causal_p2/fpn_pan_p2_seed0.yml) loads the graph.
Use that entry rather than passing the graph directly to `--config`.
See the [evaluation commands](PAPER_EVALUATION_FREEZE.md#commands).
The SARD and VisDrone2019 budget controls require their own weights.

For this checkpoint the epoch-131 log reports AP = 0.268659595531
(26.87% in Table 7). A separate EMA/deploy check on 548 validation images
returned 26.85935% (26.86%). The latter is not the training-log value.
Use the full-precision JSON for rounding, not the three-decimal console output.
The validation annotation SHA-256 is
`88c33f14f17f3d8e7199882fe553825276508364f28a6d8e0d31ae31a437907b`.

## Author-Provided Training Result Archive

Baidu Netdisk is an additional download location:

```text
Baidu Netdisk: https://pan.baidu.com/s/1ZkrMin5tb2IFsejybHesAQ?pwd=0871
Extraction code: 0871
Archive label: 训练结果
```

The archive should be treated as the source of trained checkpoints and raw
training/evaluation logs. Git still excludes binary checkpoint files and local
training outputs.

## Which Checkpoint to Report

Use `best_stg2.pth`.

The training solver first searches for the best validation AP before epoch 120
and writes `best_stg1.pth`. At epoch 120, it restores that state, resets EMA,
disables strong augmentation and multi-scale sampling, and performs final
refinement. The best checkpoint from this second stage is written to
`best_stg2.pth`.

`last.pth` is intended for resuming the first stage. Historical `best.pth`
files may be copies of stage 1 and should not be used in the reviewer package.

## Weight Source

The checkpoint dictionary normally contains:

```text
model
ema
optimizer
lr_scheduler
last_epoch
```

Paper evaluation uses the EMA module when `use_ema: True`. The benchmark script
therefore selects `ema.module` by default. Its JSON output records:

- selected weight source;
- total source keys;
- loaded keys;
- missing keys;
- unexpected keys;
- skipped keys.

Any material mismatch indicates that the checkpoint and architecture config do
not belong to the same experiment.

## Validation Example

Follow the [evaluation guide](PAPER_EVALUATION_FREEZE.md#commands) to set the
local checkpoint, annotation, images and output directory for each run.

```bash
python scripts/paper_evaluate.py infer --config configs/experiments/seadronessee_odv2/drq_detr.yml
```

Do not pair:

- a P2-32 checkpoint with `drq_detr_p2_64.yml`;
- a Q96 checkpoint with the final Q64 config;
- a different dataset head without deliberate head conversion;
- generated sensitivity metadata with a different architecture YAML;
- `best_stg1.pth` metrics with a table labeled as the final model.
