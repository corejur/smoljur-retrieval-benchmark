"""Run smoljur-rag over the redator gold set and write the team scorer's input (`id`, `question_idx`, `model_answer`).

    uv run --no-project --with-editable ~/Code/smoljur-rag --with pyarrow python scripts/redator/eval.py COMMAND ...

    answer GOLD.parquet OUT.parquet --url URL         the deployed service (POST /answer), message by message
    answer-topk TOPK.parquet OUT.parquet --url URL    the generator alone over a top-k dataset's chunks (vLLM /v1 URL)
    audit-extraction GOLD.parquet                     extracted questions against `question_texts`

GOLD is `CEIA-COREJUR/redator-test-gold` (`id`, `query`, `data`, `question_texts`); TOPK is a top-k dataset with one
row per question (`document_id`, `query_id`, `question`, `chunks`), like `redator-test-gold-rag-top5-emb0.6b`. The
answer is the reply as written, `N/A` included: the scorer counts a missing answer as wrong. A message the service
refuses or fails on, or whose extracted questions differ from `question_texts` (so answers would be scored against
the wrong questions), gives no rows: its questions count as unanswered. The counts go to stderr, never text.

Outputs hold questions and answers from the documents: keep them under the gitignored `data/`.
"""

from __future__ import annotations

import argparse
import http.client
import json
import re
import sys
import urllib.error
import urllib.request
from collections import Counter
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))  # documents never go to an env proxy
#: The service's failure reasons (README); any other detail (a proxy's page, echoed text) is never logged.
_REASONS = frozenset({
    "request_timeout", "length_required", "message_too_large", "invalid_request", "no_question_marker",
    "no_questions", "too_many_questions", "question_too_long", "empty_document", "model_service_unavailable",
})
_SCHEMA = pa.schema([("id", pa.string()), ("question_idx", pa.int64()), ("model_answer", pa.string())])


def _post(url: str, row: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any] | str]:
    """The service's answer to one row, or a failure label (status and reason, never text)."""
    body = json.dumps({"query": row["query"], "data": row["data"]}).encode("utf-8")
    request = urllib.request.Request(f"{url.rstrip('/')}/answer", body, {"Content-Type": "application/json"})
    try:
        with _OPENER.open(request, timeout=1800) as response:
            reply = json.loads(response.read())
        return row, reply if _well_formed(reply) else "malformed_reply"
    except urllib.error.HTTPError as error:
        with error:
            try:
                detail = json.loads(error.read()).get("detail")
            except (ValueError, AttributeError, OSError, http.client.HTTPException):
                detail = None
        return row, f"http_{error.code}" + (f":{detail}" if detail in _REASONS else "")
    except (urllib.error.URLError, http.client.HTTPException, OSError, ValueError) as error:
        return row, f"failed:{type(error).__name__}"


def _well_formed(result: Any) -> bool:
    questions, answers = (result.get(key) if isinstance(result, dict) else None for key in ("questions", "answers"))
    return (
        isinstance(questions, list)
        and isinstance(answers, list)
        and len(questions) == len(answers)
        and all(isinstance(text, str) and _encodable(text) for text in questions + answers)
    )


def _encodable(text: str) -> bool:
    try:
        text.encode()
    except UnicodeEncodeError:
        return False
    return True


def _aligned(row: dict[str, Any], questions: list[str]) -> bool:
    """The service extracted exactly the gold questions, so answer i scores against `question_texts[i]`."""
    return questions == [" ".join(str(text).split()) for text in row["question_texts"]]


def _answer(args: argparse.Namespace) -> list[dict[str, Any]]:
    rows = pq.read_table(args.source, columns=["id", "query", "data", "question_texts"]).to_pylist()[: args.limit]
    out, counts = [], Counter()
    with ThreadPoolExecutor(args.workers) as pool:
        for done, (row, result) in enumerate(pool.map(lambda r: _post(args.url, r), rows), 1):
            if isinstance(result, str):  # a failure label from `_post`
                counts[result] += 1
            elif not _aligned(row, result["questions"]):
                counts["misaligned_questions"] += 1
            else:
                out += [{"id": row["id"], "question_idx": i, "model_answer": a} for i, a in enumerate(result["answers"])]
                counts["answered_messages"] += 1
            if done % 50 == 0:
                print(f"{done}/{len(rows)} messages", file=sys.stderr)
    print(json.dumps(dict(sorted(counts.items()))), file=sys.stderr)
    return out


def _answer_topk(args: argparse.Namespace) -> list[dict[str, Any]]:
    from smoljur_rag import RemoteGenerator, ServiceError, generate_answers

    generator = RemoteGenerator(args.url)
    try:
        rows = [r for r in pq.read_table(args.source).to_pylist()[: args.limit] if r["chunks"]]
        out, failed = [], 0
        for start in range(0, len(rows), 64):
            batch = rows[start : start + 64]
            items = [(r["question"], [c["text"] for c in r["chunks"]], None) for r in batch]
            try:
                replies = generate_answers(items, generator=generator)
            except ServiceError as error:
                failed += len(batch)
                print(f"batch at {start} failed: {error}", file=sys.stderr)
                continue
            for row, reply in zip(batch, replies):
                index = int(re.search(r":(?:q|gold)(\d+)$", row["query_id"]).group(1))
                out.append({"id": row["document_id"], "question_idx": index, "model_answer": reply})
            print(f"{len(out)}/{len(rows)} questions", file=sys.stderr)
        print(json.dumps({"failed_questions": failed}), file=sys.stderr)
        return out
    finally:
        generator.close()


def _audit(args: argparse.Namespace) -> None:
    from smoljur_rag.questions import PipelineInputError, extract_questions

    counts = Counter()
    for row in pq.read_table(args.source, columns=["query", "question_texts"]).to_pylist():
        expected = [" ".join(str(text).split()) for text in row["question_texts"]]
        try:
            questions = extract_questions(row["query"] or "")
        except PipelineInputError as error:
            counts[f"refused:{error.reason}"] += 1
            continue
        matched = len(questions) == len(expected) and all(q.text == t for q, t in zip(questions, expected))
        counts["rows_matching" if matched else "rows_differing"] += 1
        counts["questions_expected"] += len(expected)
    print(json.dumps(dict(sorted(counts.items())), indent=2))


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("answer", "answer-topk"):
        command = commands.add_parser(name)
        command.add_argument("source", type=Path)
        command.add_argument("output", type=Path)
        command.add_argument("--url", required=True)
        command.add_argument("--limit", type=int)
        if name == "answer":
            command.add_argument("--workers", type=int, default=4, help="messages in flight (the service runs 4)")
    commands.add_parser("audit-extraction").add_argument("source", type=Path)
    args = parser.parse_args(argv)

    if args.command == "audit-extraction":
        _audit(args)
        return 0
    rows = _answer(args) if args.command == "answer" else _answer_topk(args)
    keys = {(r["id"], r["question_idx"]) for r in rows}
    if len(keys) != len(rows):
        raise SystemExit("some (id, question_idx) is answered twice")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows, schema=_SCHEMA), args.output)
    print(json.dumps({"rows": len(rows), "N/A": sum(r["model_answer"] == "N/A" for r in rows)}), file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
