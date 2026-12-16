#!/usr/bin/env bash
# MMMl 1.5B на одной видеокарте NVIDIA с 16 ГБ.
#
# Нужно: GPU Ampere или новее (RTX 30xx/40xx/50xx, RTX A4000 …) — для bf16;
#        Linux или WSL2; pip install -r requirements.txt torchao
#
# Память (python -m mmml.memory --preset 1.5b --batch-size 32):
#   веса bf16 2.8 ГиБ + градиенты 2.8 + AdamW8bit 2.9 + активации ~1.7 ≈ 11 ГиБ.
# Если памяти не хватает: --batch-size 16 --grad-accum 8.
# Если остаётся много свободной: --batch-size 64 --grad-accum 2 (≈ 12.7 ГиБ).
# Можно добавить --compile (быстрее, но первые шаги идут дольше из-за компиляции).
# Продолжить прерванное обучение: тот же скрипт с --resume.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}

python -m mmml.train \
  --preset 1.5b \
  --param-dtype bfloat16 --optim adamw8bit --grad-ckpt \
  --batch-size 32 --grad-accum 4 \
  --lr 2e-4 --warmup 500 --steps 10000 \
  --eval-every 500 --eval-n 20 --eval-batch-size 32 \
  --save-every 1000 --log-every 20 \
  --out runs/1.5b \
  "$@"
