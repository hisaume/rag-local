import pytest

from rag.documents import chunking


def test_original_text_and_line_references() -> None:
    text = "Café birds fly.\n\nDogs stay home.\n"
    chunks = chunking.chunk_text(text, size=500, overlap=75)

    assert [(c.content, c.line_start, c.line_end) for c in chunks] == [
        ("Café birds fly.\n\nDogs stay home.", 1, 3)
    ]


def test_chunks_overlap_cover_and_reproduce() -> None:
    text = "\n".join(f"The bird number {i} flies over the lake." for i in range(30))
    chunks = chunking.chunk_text(text, size=30, overlap=5)

    assert len(chunks) > 2
    assert chunks == chunking.chunk_text(text, size=30, overlap=5)
    assert chunks[0].line_start == 1
    assert chunks[-1].line_end == 30
    assert all(c.content in text for c in chunks)
    assert all(
        a.line_end >= b.line_start for a, b in zip(chunks, chunks[1:], strict=False)
    )
    assert all(
        len(chunking.tokenizer().encode(c.content, add_special_tokens=False).ids) <= 30
        for c in chunks
    )


def test_pinned_chunk_boundaries_do_not_start_in_a_wordpiece() -> None:
    text = "The red bird flies.\n\nThe blue fish swims.\n\nThe brown dog runs."
    chunks = chunking.chunk_text(text, size=8, overlap=2)
    assert [(c.content, c.line_start, c.line_end) for c in chunks] == [
        ("The red bird flies.", 1, 1),
        ("flies.\n\nThe blue fish swims.", 1, 3),
        ("swims.\n\nThe brown dog runs.", 3, 5),
    ]


@pytest.mark.parametrize("word", ["Cafe\u0301", "naive\u0308", "a\u0301\u0327"])
def test_trailing_decomposed_accents_preserve_original_text(word: str) -> None:
    chunks = chunking.chunk_text(word, size=500, overlap=75)
    assert [(c.content, c.line_start, c.line_end) for c in chunks] == [(word, 1, 1)]


def test_decomposed_accent_at_internal_chunk_boundary() -> None:
    text = "Cafe\u0301\n\nBirds fly home."
    chunks = chunking.chunk_text(text, size=1, overlap=0)
    assert chunks[0].content == "Cafe\u0301"
    assert chunks[0].line_start == chunks[0].line_end == 1
    assert chunks[1].line_start == 3
