#!/bin/bash
# Full GSM8K run for a 24 GB GPU. Safe to rerun: finished blocks are skipped.
cd "$(dirname "$0")"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
OUT=runs/l4
mkdir -p $OUT
gate() { pixi run python gate.py --n 1319 --chunk 32 --out $OUT "$@"; }

gate --only bf16_batch1 > $OUT/a.log 2>&1 &
gate --only reference bf16 bf16_eager rope_10k rope_500k duplicate_layer > $OUT/b.log 2>&1 &
gate --only fp16 bf16_batch4 crude_quant temperature no_template repetition_penalty mask_dropped > $OUT/c.log 2>&1 &
wait
gate | tee $OUT/report.txt
