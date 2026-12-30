"""Check the paper tables against Zenodo 2.0 without loading a model."""
import argparse
import csv
import hashlib
import io
import json
from decimal import Decimal, InvalidOperation
from pathlib import Path
from zipfile import BadZipFile, ZipFile

REPO = Path(__file__).resolve().parents[1]
EVIDENCE = REPO / "docs/paper_evidence"
ARCHIVE = "01_Results_and_Configurations.zip"


def read_member(root, archive, name):
    """Read a member from a merged extraction, a per-ZIP folder, or the ZIP."""
    if Path(name).anchor or ".." in Path(name).parts:
        raise ValueError(f"Invalid archive member: {name}")
    for directory in (root, root / Path(archive).stem):
        path = directory / name
        if path.is_file():
            return path.read_bytes()
    with ZipFile(root / archive) as source:
        return source.read(name)


def read_csv(root, name):
    data = read_member(root, ARCHIVE, name)
    return list(csv.DictReader(io.StringIO(data.decode("utf-8-sig"))))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def metric_values(root, name):
    values = {}
    for row in read_csv(root, "results/" + name):
        key = tuple(row[k] for k in ("Experiment", "Dataset", "Split", "Metric"))
        require(key not in values, f"Duplicate metric: {key}")
        values[key] = Decimal(row["Value"])
    return values


def check_rows(root, table, rows, metrics, index):
    source = read_csv(root, f"tables/Table_{table}.csv")
    require(rows == source, f"Table {table} differs from the repository")
    fields = ("Experiment", "Dataset", "Split")
    count = 0
    for row in rows:
        key = (table, row["Row"])
        require(all(index[key][k] == row[k] for k in fields), f"Index mismatch: {key}")
        for name in ("AP", "AP50", "AP75", "APs", "APm", "APl", "AR@100", "Params (M)"):
            if name not in row:
                continue
            metric = "Trainable parameters" if name == "Params (M)" else name
            value = metrics[tuple(row[k] for k in fields) + (metric,)]
            display = f"{value / 1_000_000:.3f}" if name == "Params (M)" else f"{value:.2f}"
            require(display == row[name], f"{key} {name}: {display} != {row[name]}")
            count += 1
    print(f"Table {table}: {len(rows)} rows match; {count} values checked from source metrics.")
    for row in rows:
        print("  " + "  ".join(f"{k}={v}" for k, v in row.items()))


def check_configs(root, entries):
    manifest = json.loads((REPO / "scripts/experiments.json").read_text(encoding="utf-8"))
    registered = [cfg for group in manifest.values() for cfg in group.values()]
    expected = {r["Configuration"] for r in entries if r["Configuration"]}
    require(len(registered) == len(expected) and set(registered) == expected, "Experiment map mismatch")
    digests = json.loads((EVIDENCE / "config_sha256.json").read_text(encoding="utf-8"))
    require(expected <= set(digests), "Missing experiment hash")
    for path, digest in digests.items():
        content = (REPO / path).read_bytes().replace(b"\r\n", b"\n")
        require(hashlib.sha256(content).hexdigest() == digest, f"Config hash mismatch: {path}")
        archived = read_member(root, ARCHIVE, path).replace(b"\r\n", b"\n")
        require(content.rstrip(b"\n") == archived.rstrip(b"\n"), f"Config differs: {path}")
    print(f"{len(registered)} model entries, {len(digests)} configuration files verified.")


def check_files(root, entries):
    checked = {}
    for archive, path, digest in [("Checkpoint ZIP", "Checkpoint", "SHA256"),
                                  ("Prediction ZIP", "Predictions", "Prediction SHA256")]:
        for row in entries:
            if not row[path]:
                continue
            key = (row[archive], row[path])
            if key not in checked:
                checked[key] = hashlib.sha256(read_member(root, *key)).hexdigest()
            require(checked[key] == row[digest], f"SHA-256 mismatch: {row[path]}")
    print(f"{len(checked)} checkpoint and prediction files verified.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path, help="Directory containing archive 01 or its contents")
    parser.add_argument("--table", choices=list("345678"), help="Show a single table (default: all)")
    parser.add_argument("--files", action="store_true", help="Also hash the files in archives 02–05")
    args = parser.parse_args()
    try:
        tables = json.loads((EVIDENCE / "official_results.json").read_text(encoding="utf-8"))["tables"]
        entries = read_csv(args.root, "Index.csv")
        with (EVIDENCE / "Index.csv").open(encoding="utf-8-sig", newline="") as stream:
            require(entries == list(csv.DictReader(stream)), "Index.csv differs from the repository")
        index = {(r["Table"], r["Row"]): r for r in entries}
        expected = {(t, r["Row"]) for t, rows in tables.items() for r in rows}
        require(len(entries) == len(index) and set(index) == expected, "Missing or duplicate table row")
        check_configs(args.root, entries)
        if args.files:
            check_files(args.root, entries)
        validation = metric_values(args.root, "Tables_4_to_8.csv")
        for table in [args.table] if args.table else tables:
            metrics = metric_values(args.root, "Table_3_COCO.csv") if table == "3" else validation
            check_rows(args.root, table, tables[table], metrics, index)
    except (OSError, KeyError, InvalidOperation, BadZipFile, ValueError) as exc:
        parser.exit(1, f"Archive verification failed: {exc}\n")


if __name__ == "__main__":
    main()
