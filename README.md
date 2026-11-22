# SmolJur chunker

One file, `chunker.py`, that turns a source document into retrieval chunks:
HTML → plain text → cleaned text → chunks. It is the benchmark's v4 chunker
with review fixes (chunk IDs carry `v4-o200k-2`), so its chunks differ from the
benchmarked 1024-token generation (`v4-o200k-1`) for about half the documents.

## Usage

```bash
pip install -r requirements.txt
python chunker.py document.json chunks.jsonl     # "-" reads the document from stdin
```

`document.json` is one row of the redator v4 source CSV as a JSON object. Only
`id` and `data` (the document HTML) are used; other columns are ignored:

```json
{"id": "doc-1", "data": "<p id=\"p-0\">Ana apresentou pedido de revisão...</p>"}
```

Each line of `chunks.jsonl` is one chunk:

```json
{"chunk_id": "doc-1:v4-o200k-2:0000:0-200", "document_id": "doc-1", "chunk_index": 0,
 "text": "...", "token_count": 35, "start_offset": 0, "end_offset": 200,
 "section": "", "chunk_type": "prose"}
```

Sizes are o200k_base tokens: 1024 max, 640 target, 128 overlap, 128 minimum.
Change them with `--max-tokens`, `--target-tokens`, `--overlap-tokens` and
`--minimum-tokens`.

Offsets index the cleaned document text (`clean_text(html_to_text(data))`), and
a chunk's text is exactly `cleaned[start_offset:end_offset]`. The one exception
is a table chunk, which starts with the table's header row(s) repeated, followed
by that exact slice.

## From Python

```python
from chunker import chunk_document, html_to_text, clean_text, chunk_text, write_chunks

chunks = chunk_document({"id": "doc-1", "data": html})   # all three steps
text = clean_text(html_to_text(html))                     # or step by step
chunks = chunk_text("doc-1", text)
write_chunks(chunks, "chunks.jsonl")
```
