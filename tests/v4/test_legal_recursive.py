from __future__ import annotations

import pytest

from scripts.v4.legal_recursive import (
    ChunkingConfig,
    chunk_document,
    chunk_documents,
)


class CharacterLengthCounter:
    """Deterministic counter test double for forcing recursive splits."""

    def count(self, text: str) -> int:
        return len(text)


def config(**overrides: int) -> ChunkingConfig:
    values = {
        "max_words": 64,
        "target_words": 48,
        "overlap_words": 8,
        "minimum_words": 8,
    }
    values.update(overrides)
    return ChunkingConfig(**values)


def test_long_single_line_uses_word_fallback_and_preserves_limit() -> None:
    text = " ".join(f"word{i}" for i in range(80))
    chunks = chunk_document(
        {"document_id": "doc-1", "text": text},
        CharacterLengthCounter(),
        config(),
    )

    assert len(chunks) > 1
    assert all(chunk.word_count <= 64 for chunk in chunks)
    assert all(text[chunk.start_offset : chunk.end_offset] == chunk.text for chunk in chunks)
    assert any(
        chunks[index].start_offset < chunks[index - 1].end_offset
        for index in range(1, len(chunks))
    )


def test_headings_create_sections_without_crossing_them() -> None:
    text = "I – DOS FATOS\nFato curto.\nII – DO DIREITO\nFundamento curto."
    chunks = chunk_document(
        {"document_id": "doc-2", "text": text},
        CharacterLengthCounter(),
        config(max_words=128, target_words=100),
    )

    assert len(chunks) == 1
    assert chunks[0].section == "I – DOS FATOS | II – DO DIREITO"
    assert "I – DOS FATOS" in chunks[0].text
    assert "II – DO DIREITO" in chunks[0].text


def test_table_chunks_repeat_header_and_preserve_rows() -> None:
    rows = "\n".join(f"| {index} | {'x' * 20} |" for index in range(10))
    text = f"| Item | Valor |\n| --- | --- |\n{rows}"
    chunks = chunk_document(
        {"document_id": "doc-table", "text": text},
        CharacterLengthCounter(),
        config(max_words=100, target_words=80),
    )

    assert len(chunks) > 1
    assert all(chunk.chunk_type == "table" for chunk in chunks)
    assert all(chunk.text.startswith("| Item | Valor |\n| --- | --- |") for chunk in chunks)
    assert all(chunk.word_count <= 100 for chunk in chunks)


def test_oversized_header_only_table_respects_hard_limit() -> None:
    text = "| " + " ".join(f"value{index}" for index in range(80)) + " |"

    chunks = chunk_document(
        {"document_id": "doc-header-only-table", "text": text},
        config=config(max_words=20, target_words=15),
    )

    assert len(chunks) > 1
    assert all(chunk.chunk_type == "table" for chunk in chunks)
    assert all(chunk.word_count <= 20 for chunk in chunks)


def test_short_prose_tail_is_merged_with_preceding_table_context() -> None:
    table = (
        "| Processo | Distribuição |\n"
        "| --- | --- |\n"
        "| 123 | 04/09/2025 |"
    )
    text = f"{table}\nEmitida em: 12/09/2025"
    chunks = chunk_document(
        {"document_id": "doc-mixed-tail", "text": text},
        CharacterLengthCounter(),
        config(max_words=128, target_words=100, minimum_words=30),
    )

    assert len(chunks) == 1
    assert chunks[0].chunk_type == "mixed"
    assert chunks[0].text == text


def test_page_separator_is_removed_and_is_a_hard_boundary() -> None:
    text = (
        "Primeiro documento.\nPÁGINA DE SEPARAÇÃO\nSegundo documento.\n"
        "PÁGINA DE SEPARAÇÃO (Gerada automaticamente pelo sistema.)\nTerceiro documento."
    )
    chunks = chunk_document(
        {"document_id": "doc-3", "text": text},
        CharacterLengthCounter(),
        config(max_words=128, target_words=100),
    )

    assert len(chunks) == 3
    assert all("PÁGINA DE SEPARAÇÃO" not in chunk.text for chunk in chunks)


def test_a_separator_line_with_content_keeps_its_content_in_the_next_document() -> None:
    # PDF extraction can run the separator page and the next document's first lines together into one line;
    # only a bare marker is noise.
    joined = (
        "PÁGINA DE SEPARAÇÃO (Gerada automaticamente pelo sistema.) Tipo documento: PETIÇÃO INICIAL "
        "EXCELENTÍSSIMO SENHOR JUIZ. MARIA SOUZA, brasileira"
    )
    text = f"Primeiro documento.\n{joined}\nSegundo documento."
    chunks = chunk_document(
        {"document_id": "doc-4", "text": text},
        CharacterLengthCounter(),
        config(max_words=512, target_words=400),
    )

    assert [chunk.text for chunk in chunks] == ["Primeiro documento.", f"{joined}\nSegundo documento."]
    assert text[chunks[1].start_offset : chunks[1].end_offset] == chunks[1].text


def test_invalid_configuration_is_rejected() -> None:
    with pytest.raises(ValueError, match="overlap_words"):
        chunk_documents(
            [{"document_id": "doc", "text": "text"}],
            CharacterLengthCounter(),
            ChunkingConfig(target_words=10, overlap_words=10),
        )



class LeadingSpaceMergesCounter:
    """Like o200k on " contrato": a leading space merges with the next characters, so stripping adds a unit."""

    def count(self, text: str) -> int:
        return max(len(text) - 2, 0) if text.startswith(" ") else len(text)


def test_a_long_unbroken_run_after_a_short_lead_in_stays_within_max_words() -> None:
    text = "Fls. 12 " + "x" * 200
    chunks = chunk_document(
        {"document_id": "doc-1", "text": text},
        LeadingSpaceMergesCounter(),
        config(),
    )

    assert all(chunk.word_count <= 64 for chunk in chunks)
    assert "".join(chunk.text for chunk in chunks).count("x") >= 200
