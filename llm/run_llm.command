#!/bin/bash
cd "$(dirname "$0")"
echo "LLM baseline: setting up (first time takes a few minutes)..."
PY=$(command -v python3)
[ -d venv ] || "$PY" -m venv venv
source venv/bin/activate
pip install -q --upgrade pip
pip install -q torch transformers accelerate scikit-learn pandas numpy
caffeinate -dims python run_llm.py 2>&1 | tee -a run_output.txt
echo "Finished. You can close this window."
