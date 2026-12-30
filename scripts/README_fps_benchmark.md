# Table 8: forward latency and throughput

Extract [archive 04](../docs/CHECKPOINTS.md) into `artifacts/`.
The [manifest](fps_benchmark_manifest.json) selects the VisDrone2019 DEIM-S
and DRQ-DETR checkpoints. Run from the repository root:

```bash
python scripts/benchmark_fps.py --checkpoint-root artifacts --device cuda:0 --imgsz 640 --batch-size 1 --precision fp32 --warmup 30 --iters 100 --no-postprocess --stop-on-error
```

This measures the unfused model on synthetic GPU inputs. It excludes image
loading, preprocessing and postprocessing. See [timing scope](../docs/FPS_TIMING_SCOPE_AUDIT.md).
Measurements are written to `outputs/benchmarks/fps_results.csv` and
`outputs/benchmarks/fps_results.json`. Use `--output` and `--json-output` to
choose new paths. Timing depends on the hardware and runtime environment.

To check the archived RTX 4060 Ti measurements, use archive 01:

```bash
python scripts/verify_archive.py --root artifacts --table 8
```
