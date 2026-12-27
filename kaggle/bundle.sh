#!/bin/sh
# Collect what the GPU runs need into one private Kaggle dataset folder.
cd "$(dirname "$0")/.." && rm -rf kaggle/data && mkdir -p kaggle/data
cp data/corpus.jsonl data/companies.json data/splits.json data/questions_*.json src/agent.py src/tools.py src/score.py src/concepts.py kaggle/data/
echo '{"title": "filings-agent-data", "id": "meetbabariya/filings-agent-data", "licenses": [{"name": "CC-BY-4.0"}]}' > kaggle/data/dataset-metadata.json
