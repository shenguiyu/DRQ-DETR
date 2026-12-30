"""Recompute and check Table 3 from the Zenodo 2.0 predictions (CPU only)."""

import argparse
import gzip
import hashlib
import io
import json
import sys
from contextlib import redirect_stdout
from pathlib import Path
from zipfile import BadZipFile

from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from verify_archive import read_csv, read_member

PREDICTIONS = "05_Table3_Predictions.zip"
METRICS = {"AP": 0, "AP50": 1, "AP75": 2, "APs": 3, "APm": 4, "APl": 5, "AR@100": 8}


def ground_truth(path, counts, allow_mismatch):
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    matched = digest == counts["annotation_sha256"].lower()
    if not matched:
        message = f"SHA-256 mismatch for {path}; expected {counts['annotation_sha256']}, got {digest}"
        if not allow_mismatch:
            raise ValueError(message)
        print(f"WARNING: {message}. Scoring unverified annotations.", file=sys.stderr)
    coco = COCO()
    coco.dataset = json.loads(raw)
    coco.dataset.setdefault("info", {})
    for annotation in coco.dataset["annotations"]:
        annotation.setdefault("iscrowd", 0)
    coco.createIndex()
    if len(coco.imgs) != int(counts["json_images"]) or len(coco.imgs) != len(coco.dataset["images"]):
        raise ValueError(f"Unexpected image count or duplicate IDs in {path}")
    return coco, matched


def score(coco, dataset, predictions):
    categories = set(coco.getCatIds())
    if dataset == "SeaDronesSee-ODv2":
        categories.discard(0)  # "ignored" here; a real class on SARD and VisDrone.
    seen = set()
    detections = []
    with gzip.GzipFile(fileobj=io.BytesIO(predictions)) as stream:
        for line in stream:
            item = json.loads(line)
            image_id = int(item["image_id"])
            if image_id in seen or coco.imgs.get(image_id, {}).get("file_name") != item["file_name"]:
                raise ValueError(f"Duplicate or mismatched image: {image_id}")
            seen.add(image_id)
            for det in item["detections"]:
                category = int(det["category_id"])
                if dataset == "SeaDronesSee-ODv2" and category == 0:
                    continue
                if category not in categories:
                    raise ValueError(f"Unknown category {category} in image {image_id}")
                x1, y1, x2, y2 = det["bbox_xyxy"]
                detections.append({
                    "image_id": image_id, "category_id": category,
                    "bbox": [x1, y1, x2 - x1, y2 - y1], "score": float(det["score"]),
                })
    if seen != set(coco.imgs) or not detections:
        raise ValueError(f"Missing images or empty detections for {dataset}")
    evaluator = COCOeval(coco, coco.loadRes(detections), "bbox")
    evaluator.params.catIds = sorted(categories)
    evaluator.params.maxDets = [1, 10, 100]
    evaluator.evaluate()
    evaluator.accumulate()
    evaluator.summarize()
    return {name: f"{100 * evaluator.stats[i]:.2f}" for name, i in METRICS.items()}


def check(root, selections, allow_annotation_mismatch):
    index = [r for r in read_csv(root, "Index.csv") if r["Table"] == "3"]
    table = read_csv(root, "tables/Table_3.csv")
    counts = read_csv(root, "results/annotation_counts.csv")
    mismatches = 0
    total = 0
    for dataset, split, path in selections:
        rows = [r for r in table if (r["Dataset"], r["Split"]) == (dataset, split)]
        if len(rows) != 4 or {r["Method"] for r in rows} != {"YOLO11s", "RT-DETR", "DEIM", "DRQ-DETR"}:
            raise ValueError(f"Expected four Table 3 methods for {dataset} {split}")
        splits = [r for r in counts if (r["dataset"], r["split"]) == (dataset, split)]
        if len(splits) != 1:
            raise ValueError(f"Expected one annotation record for {dataset} {split}")
        with redirect_stdout(io.StringIO()):
            coco, matched = ground_truth(path, splits[0], allow_annotation_mismatch)
        status = "OK" if matched else "MISMATCH (override)"
        print(f"{dataset} {split}: {len(coco.imgs)} images, annotation SHA-256 {status}", flush=True)
        for row in rows:
            keys = ("Row", "Dataset", "Split", "Experiment")
            matches = [r for r in index if all(r[k] == row[k] for k in keys)]
            if len(matches) != 1 or matches[0]["Prediction ZIP"] != PREDICTIONS:
                raise ValueError(f"Missing or ambiguous Index.csv entry for {row['Experiment']}")
            entry = matches[0]
            name = entry["Predictions"]
            blob = read_member(root, PREDICTIONS, name)
            if hashlib.sha256(blob).hexdigest() != entry["Prediction SHA256"].lower():
                raise ValueError(f"SHA-256 mismatch for {name}")
            with redirect_stdout(io.StringIO()):
                scores = score(coco, dataset, blob)
            values = " ".join(f"{key}={value}" for key, value in scores.items())
            errors = [f"{key} expected {row[key]}" for key in scores if scores[key] != row[key]]
            status = "MISMATCH: " + ", ".join(errors) if errors else "OK"
            print(f"  {row['Method']}: {values} [{status}]", flush=True)
            total += len(scores)
            mismatches += len(errors)
    print(f"{total - mismatches}/{total} metrics match tables/Table_3.csv at two decimals (%).")
    return int(mismatches != 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path, help="Folder containing ZIPs 01 and 05 or their contents")
    parser.add_argument("--sard", type=Path, help="SARD test COCO JSON")
    parser.add_argument("--sea", type=Path, help="SeaDronesSee-ODv2 validation COCO JSON")
    parser.add_argument("--visdrone", type=Path, help="VisDrone2019 test-dev COCO JSON")
    parser.add_argument(
        "--allow-annotation-mismatch", action="store_true",
        help="Warn instead of aborting on annotation SHA-256 differences only, e.g. reformatted JSON",
    )
    args = parser.parse_args()
    datasets = [("SARD", "test", args.sard), ("SeaDronesSee-ODv2", "validation", args.sea),
                ("VisDrone2019", "test-dev", args.visdrone)]
    selections = [item for item in datasets if item[2] is not None]
    if not selections:
        parser.error("provide at least one of --sard, --sea, --visdrone")
    try:
        return check(args.root, selections, args.allow_annotation_mismatch)
    except (BadZipFile, OSError, KeyError, ValueError) as exc:
        print(f"Table 3 verification failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
