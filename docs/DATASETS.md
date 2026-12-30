# Dataset Preparation

DRQ-DETR expects COCO detection JSON files with `images`, `annotations`, and
`categories` arrays. Bounding boxes must use COCO `xywh` format in absolute
pixels, and every annotation must reference an existing image and category.

## Table 3 annotations

Use COCO JSON files from the dataset providers with the same image IDs,
filenames and class mapping as the predictions. The images and annotation
files are not redistributed. The paths below are examples, not hardcoded.

| Scorer flag | Split | Images | Example annotation path |
|---|---|---:|---|
| `--sard` | SARD test (Roboflow v17) | 570 | `data/sard/annotations/instances_test.json` |
| `--sea` | SeaDronesSee-ODv2 validation | 1547 | `data/seadronessee_odv2/annotations/instances_val.json` |
| `--visdrone` | VisDrone2019 test-dev | 1610 | `data/visdrone2019/annotations/test.json` |

Check `results/annotation_counts.csv` in [archive 01](CHECKPOINTS.md) for the
SHA-256 of each file. For example, the VisDrone2019 test-dev JSON has digest
`448c0a728e21499a4a270a579106037f87531e5e0aaa4ec812f8bd2ecf0e656a`.

## Expected training layout

```text
data/
|-- sard/
|   |-- images/train/
|   |-- images/val/
|   `-- annotations/
|       |-- instances_train.json
|       `-- instances_val.json
|-- seadronessee_odv2/
|   |-- images/train/
|   |-- images/val/
|   `-- annotations/
|       |-- instances_train.json
|       `-- instances_val.json
`-- visdrone2019/
    |-- train/images/
    |-- val/images/
    `-- annotations/
        |-- instances_train.json
        `-- instances_val.json
```

## Category Settings

### SARD

- Config: `configs/datasets/sard.yml`
- Model output slots: 1
- Remapping: disabled
- The single foreground class (human) has ID 0.

### SeaDronesSee-ODv2

- Config: `configs/datasets/seadronessee_odv2.yml`
- Model output slots: 6
- Remapping: disabled
- Category id 0 is retained as an ignored slot.
- Five foreground categories are evaluated: swimmer, boat, jetski,
  life-saving appliance, and buoy.

Do not collapse this config to five slots unless both annotations and all
checkpoints are converted consistently.

### VisDrone2019

- Config: `configs/datasets/visdrone2019.yml`
- Model output slots: 10
- Class order: pedestrian, people, bicycle, car, van, truck, tricycle,
  awning-tricycle, bus, motor.
- Use the converted JSON files with contiguous IDs 0–9, in the order above.
  The dataset YAML sets `remap_mscoco_category: False`.
- Train and validation files must use the same ten foreground definitions.

## Annotation Audit

Before training, verify:

1. Image ids and annotation ids are unique integers.
2. Every `annotation.image_id` exists in `images`.
3. Every `annotation.category_id` exists in `categories`.
4. Every bounding box has positive width and height.
5. Bounding boxes remain inside image bounds after conversion.
6. `area` is present and consistent with the bounding box.
7. `iscrowd` is present, normally set to 0 for these experiments.
8. Train and validation category ids have identical semantics.
9. Ignored classes are handled consistently across JSON and YAML.

## Alternative Data Locations

Paths can be overridden without editing tracked files:

```bash
python train.py \
  -c configs/experiments/seadronessee_odv2/drq_detr.yml \
  --seed 0 \
  -u train_dataloader.dataset.img_folder=/datasets/SeaDronesSee/train \
     train_dataloader.dataset.ann_file=/datasets/SeaDronesSee/train.json \
     val_dataloader.dataset.img_folder=/datasets/SeaDronesSee/val \
     val_dataloader.dataset.ann_file=/datasets/SeaDronesSee/val.json
```

Dataset licenses and redistribution terms remain governed by their original
providers. Images and annotations are intentionally excluded from this source
repository.
