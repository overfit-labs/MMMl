#!/usr/bin/env bash
# MMMl 1.5B на одной видеокарте NVIDIA с 16 ГБ (например, RTX 5070 Ti / 4080 / 4060 Ti 16 ГБ).
#
# Нужно: GPU Ampere или новее (RTX 30xx/40xx/50xx, RTX A4000 …) — для bf16;
#        для RTX 50xx — PyTorch, собранный с CUDA 12.8 или новее;
#        Linux или WSL2; pip install -r requirements.txt torchao sympy
#
# Смесь задач full: + − ×, двучлены, уравнения и системы, преобразования выражений,
# корни/логарифмы/тригонометрия, производные/интегралы/пределы. 15% примеров — без
# размышления (так модель учится режиму --reasoning off / /no_think).
#
# Память (python -m mmml.memory --preset 1.5b --batch-size 24 --seq-len 512):
#   веса bf16 2.8 ГиБ + градиенты 2.8 + AdamW8bit 2.9 + активации ≈ 12.7 ГиБ.
# Микробатч ограничен бюджетом 12288 токенов: короткие задачи идут по 128 штук,
# длинные (системы 3×3, ~500 токенов) — по ~24. Не хватает памяти — уменьшите --max-tokens.
# Можно добавить --compile (быстрее, но первые шаги идут дольше из-за компиляции).
# Продолжить прерванное обучение: тот же скрипт с --resume.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}

python -m mmml.train \
  --preset 1.5b --mix full \
  --param-dtype bfloat16 --optim adamw8bit --grad-ckpt \
  --batch-size 128 --max-tokens 12288 --grad-accum 2 \
  --lr 2e-4 --warmup 1000 --steps 12000 \
  --no-think-prob 0.15 --workers 2 \
  --eval-every 1000 --eval-n 8 --eval-batch-size 32 \
  --save-every 2000 --log-every 20 \
  --out runs/1.5b \
  "$@"
