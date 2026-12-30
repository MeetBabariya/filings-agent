#!/bin/sh
# Collect what the GPU runs need into one private Kaggle dataset folder.
cd "$(dirname "$0")/.." && rm -rf kaggle/data && mkdir -p kaggle/data
cp data/corpus.jsonl data/companies.json data/splits.json data/questions_*.json data/training_train.jsonl src/agent.py src/tools.py src/score.py src/concepts.py kaggle/data/
cat data/training_train.jsonl data/training_natural.jsonl > kaggle/data/training_all.jsonl
for f in adapter_config.json adapter_model.safetensors; do cp results/lora/adapter/$f kaggle/data/v1_$f; cp results/lora2/adapter/$f kaggle/data/v2_$f; done
echo '{"title": "filings-agent-data", "id": "meetbabariya/filings-agent-data", "licenses": [{"name": "CC-BY-4.0"}]}' > kaggle/data/dataset-metadata.json
