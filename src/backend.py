from functools import cache
from typing import Any

from fastapi import Depends, FastAPI
from pydantic import BaseModel

from content_generator import ContentGenerator
from qdrant import DOCUMENT_FIELDS, FORM_FIELDS, QdrantReader

app = FastAPI()


class QueryRequest(BaseModel):
    query: str


@cache
def get_qdrant_reader() -> QdrantReader:
    """Returns the process-wide Qdrant reader, creating it on first use.

    Returns:
        A ``QdrantReader`` shared by every request.
    """
    return QdrantReader()


@cache
def get_content_generator() -> ContentGenerator:
    """Returns the process-wide content generator, creating it on first use.

    Returns:
        A ``ContentGenerator`` shared by every request.
    """
    return ContentGenerator()


def _to_response_fields(payload: dict[str, Any], fields: dict[str, str]) -> dict[str, Any]:
    """Renames snake_case payload keys to the PascalCase keys the frontend reads.

    Args:
        payload: Chunk, supplemental or form payload from Qdrant.
        fields: Mapping of response key to payload key, such as
            ``DOCUMENT_FIELDS`` or ``FORM_FIELDS``.

    Returns:
        Dict with one entry per response key. Keys missing from the payload map
        to None.

    Example:
        Turning a hit's text document fields into the shape the frontend expects::

            _to_response_fields({"document_id": 1, "file_name": "a.pdf", "document_type": "PDF"}, DOCUMENT_FIELDS)
            # {"DocumentId": 1, "FileName": "a.pdf", "DocumentType": "PDF"}
    """
    return {field: payload.get(key) for field, key in fields.items()}


@app.post("/search")
async def search_documents(
    request: QueryRequest,
    reader: QdrantReader = Depends(get_qdrant_reader),
    generator: ContentGenerator = Depends(get_content_generator),
):
    """Answers a query from the closest chunks and returns their text documents and forms.

    Args:
        request: Body holding the user's query.
        reader: Qdrant reader, injected by FastAPI.
        generator: Answer generator, injected by FastAPI.

    Returns:
        ``{"response": {...}}``. The inner dict has ``text_response``,
        ``query_documents`` (keyed by document ID in hit order, built from the
        hits' text payloads) and ``query_forms`` (from the supplemental
        documents; a document without one adds no forms), or is empty when no
        chunks match.
    """
    query_text = request.query
    print(f"🔍 Received search query: {query_text}")

    hits = reader.search(query_text)
    response = {}
    if hits:
        chunks = [hit.payload["chunk_text"] for hit in hits]
        response["text_response"] = await generator.get_chunk_response(query_text, chunks)

        documents: dict[int, dict[str, Any]] = {}
        for hit in hits:
            documents.setdefault(hit.payload["document_id"], _to_response_fields(hit.payload, DOCUMENT_FIELDS))
        response["query_documents"] = documents

        supplemental = reader.get_supplemental_documents(list(documents))
        response["query_forms"] = [
            _to_response_fields(form, FORM_FIELDS)
            for payload in supplemental.values() if payload
            for form in payload["forms"]
        ]
    return {"response": response}


# Run server using: uvicorn backend:app --reload
