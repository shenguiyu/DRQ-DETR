# Configuration map

The [experiment index](../docs/EXPERIMENTS.md) maps every paper model to its
table rows, YAML and checkpoint. Use experiment YAML files with `-c`; the files
in `models/` define network graphs, not complete training configurations.

- `datasets/`: COCO paths and category IDs. See [dataset layout](../docs/DATASETS.md).
- `experiments/{sard,seadronessee_odv2,visdrone2019}/`: dataset-specific entry points.
- `experiments/_baseline132_common.yml` and `experiments/_fair132_common.yml`: [shared training settings](../docs/REPRODUCIBILITY.md#training-settings).
- `models/drq_detr_p2_64.yml`: main graph. Select `drq_detr.yml` for Q64 and `drq_detr_q96.yml` for the staged Q96 variant.
- `experiments/visdrone2019/causal_p2/`: use [Thin-P2-only](experiments/visdrone2019/causal_p2/thin_p2_only_seed0.yml) and [FPN/PAN-P2](experiments/visdrone2019/causal_p2/fpn_pan_p2_seed0.yml) for the two intermediate rows of Table 7.

```bash
python scripts/run_experiment.py --list
python scripts/check_configs.py
```
