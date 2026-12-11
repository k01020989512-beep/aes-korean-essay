#!/bin/bash
# 데이터 양 실험(250/500건)과 2판 데이터 학습, 각 평가를 순서대로 실행
cd "$(dirname "$0")"
export HF_HUB_OFFLINE=1 PYTHONIOENCODING=utf-8
PY=../.venv/Scripts/python
O=../outputs
for n in 250 500; do
  $PY train_lora.py --n $n --out $O/lora_qwen3b_n$n > $O/train_stdout_n$n.txt 2>&1
  for s in step2test test2 dev; do $PY eval_struct.py --system ft3b --set $s --adapter $O/lora_qwen3b_n$n --tag ft3b_n$n >> $O/eval_stdout.txt 2>&1; done
done
$PY train_lora.py --n 1000 --train train_v2.jsonl --out $O/lora_qwen3b_v2 > $O/train_stdout_v2.txt 2>&1
for s in step2test test2 dev dev_v2; do $PY eval_struct.py --system ft3b --set $s --adapter $O/lora_qwen3b_v2 --tag ft3b_v2 >> $O/eval_stdout.txt 2>&1; done
echo ALL_DONE >> $O/eval_stdout.txt
