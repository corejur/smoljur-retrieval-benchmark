# Redator gold-set evaluation of smoljur-rag

Scores the production pipeline (`~/Code/smoljur-rag`, an HTTP service) on `CEIA-COREJUR/redator-test-gold` with the
team's scorer (`avaliacao_modelo/pontuar.py`). Inputs, outputs and the scorer live under the gitignored `data/`.

```bash
# 1. the service: `docker compose up` in smoljur-rag on a GPU host, tunnelled to loopback
ssh -N -L 8080:127.0.0.1:8080 <gpu-host>

# 2. answers (one row per question: id, question_idx, model_answer)
uv run --no-project --with-editable ~/Code/smoljur-rag --with pyarrow python scripts/redator/eval.py \
    answer data/redator/redator-test-gold.parquet data/redator/gold-answers.parquet --url http://127.0.0.1:8080

# 3. score: exact match, then DeepSeek Flash as judge (DEEPSEEK_API_KEY from .env)
set -a; . ./.env; set +a
uv run --no-project --with openai --with pandas --with pyarrow --with huggingface_hub --with python-dotenv \
    --with tqdm python scripts/redator/score_deepseek.py --scorer-dir data/avaliacao_modelo \
    --respostas data/redator/gold-answers.parquet

# tables of the scored runs (aggregates only)
uv run --no-project --with pandas --with pyarrow python scripts/redator/results_tables.py data/redator/tables.html \
    "Whole pipeline=data/avaliacao_modelo/resultados/deepseek-flash/gold-answers.parquet"
```

`eval.py answer-topk` runs the generator alone over a top-k dataset's chunks (vLLM URL of the generator, not the
service), and `eval.py audit-extraction` compares the extracted questions with `question_texts`.

## Results (DeepSeek Flash judge, 10,834 questions)

| Run | Accuracy | Exact match |
|---|---|---|
| Whole pipeline, 2026-12-05 | **0.816** | 0.728 |
| Generator only, published top-5 chunks | 0.798 | 0.711 |
| Generator only, published top-5 chunks + document's first chunk | 0.813 | 0.724 |

The first chunk accounts for most of the gap between the whole pipeline and the published top-5. The published
top-5 scores could not be reproduced with Qwen3-Embedding-0.6B at revision `97b0c61` and vLLM 0.30 (any query
format tried, offline or served), so that dataset was ranked under some other setup.
