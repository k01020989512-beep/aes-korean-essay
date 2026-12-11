#!/bin/bash
# v3(자유 문장 서술 추가) 학습과 평가. test3는 v3 학습 전에 작성해 고정했다.
export PYTHONIOENCODING=utf-8 HF_HUB_OFFLINE=1
PY=../.venv/Scripts/python; O=../outputs
/c/Users/User/AppData/Local/Programs/Ollama/ollama.exe stop qwen2.5:7b 2>/dev/null
$PY train_lora.py --n 1000 --train train_v3.jsonl --out $O/lora_qwen3b_v3 > $O/train_stdout_v3.txt 2>&1
for s in step2test test2 test3 dev_v3; do $PY eval_struct.py --system ft3b --set $s --adapter $O/lora_qwen3b_v3 --tag ft3b_v3 >> $O/eval_stdout_v3.txt 2>&1; done
$PY eval_struct.py --system ft3b --set test3 --tag ft3b >> $O/eval_stdout_v3.txt 2>&1
$PY eval_struct.py --system ft3b --set test3 --adapter $O/lora_qwen3b_v2 --tag ft3b_v2 >> $O/eval_stdout_v3.txt 2>&1
$PY eval_struct.py --system base3b --set test3 >> $O/eval_stdout_v3.txt 2>&1
$PY eval_struct.py --system ollama7b --set test3 >> $O/eval_stdout_v3.txt 2>&1
$PY qa_downstream.py --tag ft3b_v3 > $O/qa_stdout_v3.txt 2>&1
echo V3_DONE >> $O/eval_stdout_v3.txt
