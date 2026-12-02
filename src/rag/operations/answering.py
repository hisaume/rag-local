import json

from rag.config import Settings
from rag.domain import Answered, InsufficientEvidence, RagError, SourceReference
from rag.models.generation import EvidencePassage, generate
from rag.operations.retrieval import search

MAX_QUESTION_BYTES = 1000
MAX_EVIDENCE_BYTES = 6000


def ask(question: str, settings: Settings) -> Answered | InsufficientEvidence:
    if len(json.dumps(question).encode()) > MAX_QUESTION_BYTES:
        raise RagError("Question is too long; shorten it and try again.")

    passages: list[EvidencePassage] = []
    references: dict[int, SourceReference] = {}
    for result in search(question, settings):
        passage = EvidencePassage(id=len(passages) + 1, text=result.content)
        if len(json.dumps([*passages, passage]).encode()) <= MAX_EVIDENCE_BYTES:
            passages.append(passage)
            references[passage["id"]] = result.reference
    if not passages:
        return InsufficientEvidence()

    reply = generate(settings.ollama_url, settings.generation_model, question, passages)
    if reply is None:
        return InsufficientEvidence()
    answer, citation_ids = reply
    if any(citation_id not in references for citation_id in citation_ids):
        raise RagError("Ollama cited a passage outside the supplied evidence.")
    return Answered(answer, tuple(references[i] for i in dict.fromkeys(citation_ids)))
