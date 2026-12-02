import re
import unicodedata
from bisect import bisect_left
from functools import cache
from hashlib import sha256
from importlib.resources import files

from tokenizers import Tokenizer

from rag.domain import Chunk, RagError

TOKENIZER_REVISION = "e9b6763023c676ca8431644204f50c2b100d9aab"
TOKENIZER_SHA256 = "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66"
CHUNKER_ID = f"nomic-v1.5@{TOKENIZER_REVISION}:sha256={TOKENIZER_SHA256}:tokenizers=0.22.2:boundaries-v2"


@cache
def tokenizer() -> Tokenizer:
    data = files("rag.documents").joinpath("assets/nomic-tokenizer.json").read_bytes()
    if sha256(data).hexdigest() != TOKENIZER_SHA256:
        raise RagError(
            "Bundled tokenizer checksum mismatch; reinstall the application."
        )
    result = Tokenizer.from_str(data.decode("utf-8"))
    result.no_truncation()
    result.no_padding()
    return result


def chunk_text(text: str, *, size: int, overlap: int) -> list[Chunk]:
    if size <= 0 or not 0 <= overlap < size:
        raise RagError(
            "Chunk size must be positive and overlap must be between zero and size minus one."
        )
    encoding = tokenizer().encode(text, add_special_tokens=False)
    offsets = encoding.offsets
    tokens = encoding.tokens
    newlines = [match.start() for match in re.finditer("\n", text)]
    if not offsets:
        raise RagError("The document contains no usable text.")
    chunks = []
    start = 0
    while start < len(offsets):
        limit = min(start + size, len(offsets))
        end = limit
        if limit < len(offsets):
            lower = start + max(overlap + 1, size // 2)
            paragraphs = []
            sentences = []
            for boundary in range(lower, limit + 1):
                gap = text[offsets[boundary - 1][1] : offsets[boundary][0]]
                if re.search(r"\r?\n[ \t]*\r?\n", gap):
                    paragraphs.append(boundary)
                elif gap and text[offsets[boundary - 1][1] - 1] in ".!?":
                    sentences.append(boundary)
            if paragraphs or sentences:
                end = (paragraphs or sentences)[-1]
        if end < len(offsets) and tokens[end].startswith("##"):
            word_start = end
            while word_start > start and tokens[word_start].startswith("##"):
                word_start -= 1
            if word_start > start:
                end = word_start
        left = offsets[start][0]
        right = offsets[end - 1][1]
        while right < len(text) and unicodedata.category(text[right]) == "Mn":
            right += 1
        content = text[left:right]
        chunks.append(
            Chunk(
                content,
                bisect_left(newlines, left) + 1,
                bisect_left(newlines, right) + 1,
            )
        )
        if end == len(offsets):
            break
        next_start = max(start + 1, end - overlap)
        while next_start > start and tokens[next_start].startswith("##"):
            next_start -= 1
        start = next_start if next_start > start else end
    return chunks
