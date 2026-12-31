# Eval-Gate

A correctness gate for LLM inference. It plants realistic silent bugs in Qwen2.5-0.5B-Instruct and measures
which signals catch them above the drift that healthy setups (dtype, attention, batch size) already cause.

```
pixi run python gate.py --n 64          # run, or resume, then print the precision/recall table
pixi run python gate.py --n 64 --only fp16 bf16   # just some variants, to run in parallel
pixi run python test_gate.py            # quick checks, no GPU
```

Results are saved every 16 questions under `runs/`, so rerun the same command after a dropped session.
Changing a variant or the code that produces results gives it a new folder, so old results are never reused.
Use a separate `--out` for each machine.

`./full_run.sh` runs all 1,319 questions on a 24 GB GPU and writes `runs/l4/report.txt`.
`noise_floor.py` holds the earlier per-token experiments.
