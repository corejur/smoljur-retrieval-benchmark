"""Score answers with the team's scorer (`avaliacao_modelo/pontuar.py`), judged by the retrieval benchmark's judge.

    uv run --with openai --with pandas --with pyarrow --with huggingface_hub --with python-dotenv --with tqdm \
        python scripts/redator/score_deepseek.py --scorer-dir data/avaliacao_modelo --respostas data/redator/RUN.parquet

`pontuar.py` and its `prompt_juiz.txt` run unchanged: exact match first, the rest to the judge. Two things differ from
its own setup. The judge is DeepSeek Flash (`judge_deepseek_flash.json`, thinking off so the verdict fits its 50-token
budget), the model the benchmark used to verify citations, instead of the team's Qwen3.6 on the internal network; and
`pontuar.py` hardcodes `api_key="dummy"`, so its client is given the key from `DEEPSEEK_API_KEY`. Checkpoints and
results go to `checkpoints/deepseek-flash/` and `resultados/deepseek-flash/` in the scorer's folder, apart from any
Qwen3.6 run. Scores are comparable between runs judged here, not with Qwen3.6-judged ones.

The judge receives each question, its gold answer and the model's answer; no document text.
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import sys
from pathlib import Path
from typing import Any

JUDGE = "deepseek-flash"
CONFIG = Path(__file__).with_name("judge_deepseek_flash.json")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--scorer-dir", type=Path, required=True, help="the unpacked avaliacao_modelo folder")
    parser.add_argument("--respostas", type=Path, required=True, help="eval.py output (id, question_idx, model_answer)")
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--api-key-env", default="DEEPSEEK_API_KEY")
    args = parser.parse_args()
    key = os.environ.get(args.api_key_env)
    if not key:
        sys.exit(f"set {args.api_key_env}")

    spec = importlib.util.spec_from_file_location("pontuar", args.scorer_dir / "pontuar.py")
    assert spec is not None and spec.loader is not None
    pontuar = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pontuar)

    class KeyedOpenAI(pontuar.OpenAI):  # type: ignore[name-defined,misc]
        def __init__(self, *client_args: Any, **kwargs: Any) -> None:
            kwargs["api_key"] = key
            super().__init__(*client_args, **kwargs)

    pontuar.OpenAI = KeyedOpenAI
    pontuar.CHECKPOINT_DIR = args.scorer_dir / "checkpoints" / JUDGE
    pontuar.RESULTS_DIR = args.scorer_dir / "resultados" / JUDGE
    pontuar.main(
        argparse.Namespace(
            respostas=args.respostas,
            judge_config=CONFIG,
            judge_prompt=args.scorer_dir / "prompt_juiz.txt",
            concurrency=args.concurrency,
        )
    )


if __name__ == "__main__":
    main()
