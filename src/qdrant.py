import os
from typing import Any, Iterable, Iterator, Optional, Sequence

import numpy as np
from loguru import logger
from qdrant_client import QdrantClient, models
from sentence_transformers import SentenceTransformer

from dao.document_database import DocumentDatabase
from models.contracts import ChunkModel, DocumentModel, FormModel, Status
from utils.device import clean_device_memory, get_device
from utils.load_config import get_config, get_qdrant_host

TEXT_COLLECTION = "text"
SUPPLEMENTAL_DOCUMENTS_COLLECTION = "supplemental_documents"
TEXT_VECTOR = "chunks"
TEXT_VECTOR_SIZE = 1024
UPSERT_BATCH_SIZE = 32
WRITE_KEY_ENV = "QDRANT_WRITE_API_KEY"
READ_KEY_ENV = "QDRANT_READ_API_KEY"

DOCUMENT_FIELDS = {"DocumentId": "document_id", "FileName": "file_name", "DocumentType": "document_type"}
FORM_FIELDS = {
    "FormId": "form_id",
    "DocumentId": "document_id",
    "FormTitle": "form_title",
    "FormText": "form_text",
    "PageNo": "page_no",
    "Base64Encoding": "base64_encoding",
}


class MissingApiKeyException(Exception):
    """Raised when a required Qdrant API key is not configured."""

    def __init__(self, env_var: str):
        """Builds the error message from the missing environment variable.

        Args:
            env_var: Name of the environment variable that should hold the key.
        """
        Exception.__init__(self, f"{env_var} must be set to connect to Qdrant")


def _api_key(api_key: Optional[str], env_var: str) -> str:
    """Resolves a Qdrant API key.

    An explicit key takes precedence over the environment. Only the given
    variable is consulted.

    Args:
        api_key: Key passed by the caller, or None to read the environment.
        env_var: Environment variable holding the key.

    Returns:
        The resolved, non-empty API key.

    Raises:
        MissingApiKeyException: If neither source provides a non-empty key.
    """
    key = api_key or os.getenv(env_var)
    if not key:
        raise MissingApiKeyException(env_var)
    return key


def _connect(url: Optional[str], api_key: str) -> QdrantClient:
    """Creates an authenticated Qdrant HTTP client.

    Args:READ_KEY_ENV
        url: Qdrant server URL, or None to use the configured host.
        api_key: Key used to authenticate requests.

    Returns:
        A connected ``QdrantClient``.
    """
    logger.debug("Connecting to Qdrant")
    client = QdrantClient(url=url or get_qdrant_host(), api_key=api_key, timeout=3600, prefer_grpc=False)
    logger .debug("Connected to Qdrant")
    return client


def _as_text(value: Any) -> Any:
    """Decodes bytes to a UTF-8 string and returns any other value unchanged.

    Payloads must be JSON-serializable, and some stored fields may be bytes.

    Args:
        value: A field value read from a database model.

    Returns:
        The decoded string if ``value`` was bytes, otherwise ``value``.

    Example:
        Normalizing form fields before they go into a payload::

            _as_text(b"Zoning Lot Form")   # "Zoning Lot Form"
            _as_text(3)                    # 3
            _as_text(None)                 # None
    """
    return value.decode("utf-8") if isinstance(value, bytes) else value


def build_chunk_payload(chunk: ChunkModel, document: Optional[DocumentModel]) -> dict[str, Any]:
    """Builds the payload stored with a chunk point in the text collection.

    The payload holds the fields needed to present a search hit without
    further lookups.

    Args:
        chunk: Chunk row whose text is stored with its vector.
        document: Parent document, or None if it could not be loaded. Document
            fields are then stored as None.

    Returns:
        Payload dict with chunk and document identifiers, chunk text, file name
        and document type.

    Example:
        The writer calls this for each embedded chunk it upserts::

            payload = build_chunk_payload(chunk, documents.get(chunk.DocumentId))
            models.PointStruct(id=chunk.ChunkId, vector={...}, payload=payload)
    """
    return {
        "type": "chunk",
        "chunk_id": chunk.ChunkId,
        "document_id": chunk.DocumentId,
        "chunk_text": chunk.ChunkText,
        "file_name": document.FileName if document else None,
        "document_type": document.DocumentType if document else None,
    }


def build_supplemental_payload(document: DocumentModel, forms: Iterable[FormModel]) -> dict[str, Any]:
    """Builds the payload stored with a supplemental point: one text document's forms.

    Forms are stored once per text document rather than on each chunk to keep
    chunk payloads small. The text document's identifiers are included so a
    form referenced on its own can still name its source. Full document text
    is not included.

    Args:
        document: Text document the forms were extracted from.
        forms: Forms extracted from the document. May be empty.

    Returns:
        Payload dict with the text document's identifiers and a list of form
        dicts using the snake_case keys from ``FORM_FIELDS``.

    Example:
        The writer groups forms by text document, then builds one point each::

            payload = build_supplemental_payload(document, forms_by_document.get(document.DocumentId, []))
            payload["forms"][0]["form_title"]   # "Zoning Lot Form"
    """
    payload = {key: getattr(document, field) for field, key in DOCUMENT_FIELDS.items()}
    payload["forms"] = [{key: _as_text(getattr(form, field)) for field, key in FORM_FIELDS.items()} for form in forms]
    return payload


class QdrantWriter:
    """Creates collections and writes or deletes points.

    Requires a key with write access. Point data comes from the document
    database.
    """

    def __init__(self, url: Optional[str] = None, api_key: Optional[str] = None,
                 db: Optional[DocumentDatabase] = None):
        """Connects to Qdrant with the write key and opens the document database.

        Args:
            url: Qdrant server URL, or None to use config.
            api_key: Write key, or None to read it from the environment.
            db: Database to read chunks from, or None to open the configured one.

        Raises:
            MissingApiKeyException: If no write key is available.
        """
        self.client = _connect(url, _api_key(api_key, WRITE_KEY_ENV))
        self.db = db or DocumentDatabase(initialize_tables=False)

    def initialize_collections(self) -> None:
        """Creates any missing collections and the ``document_id`` payload index.

        Existing collections are left untouched, so this is safe to run on
        every run. The supplemental documents collection has no vectors
        because its points are only fetched by ID.
        """
        collections = {
            TEXT_COLLECTION: {
                TEXT_VECTOR: models.VectorParams(size=TEXT_VECTOR_SIZE, distance=models.Distance.COSINE)
            },
            "images": {"images": models.VectorParams(size=512, distance=models.Distance.COSINE)},
            "tables": {"tables": models.VectorParams(size=512, distance=models.Distance.COSINE)},
            SUPPLEMENTAL_DOCUMENTS_COLLECTION: None,
        }
        for collection_name, vectors_config in collections.items():
            if self.client.collection_exists(collection_name=collection_name):
                continue
            self.client.create_collection(
                collection_name=collection_name,
                vectors_config=vectors_config,
                hnsw_config=models.HnswConfigDiff(m=32, ef_construct=150),
            )
        self.client.create_payload_index(
            collection_name=TEXT_COLLECTION,
            field_name="document_id",
            field_schema=models.PayloadSchemaType.INTEGER,
        )
        logger.info("Collections initialized successfully")

    def upsert_data(self) -> bool:
        """Upserts every ``EMBEDDING_COMPLETED`` chunk and advances its status.

        Each batch's chunks are marked ``PROCESSING_COMPLETED`` after the batch
        is written. Documents are completed once all their chunks are done.

        Returns:
            True if every batch was written, False if any step failed.
        """
        try:
            document_ids: set[int] = set()
            for chunk_ids, batch_document_ids in self._upsert_chunks(self.db.get_chunks(Status.EMBEDDING_COMPLETED)):
                self.db.update_chunk_status(chunk_ids, Status.PROCESSING_COMPLETED)
                document_ids.update(batch_document_ids)
            completed_ids = self.db.complete_documents(sorted(document_ids))
            logger.debug(f"Updated document status to PROCESSING_COMPLETED for {len(completed_ids)} documents.")
            return True
        except Exception as e:
            logger.error(f"Error upserting data to Qdrant: {e}")
            return False

    def backfill_payloads(self) -> int:
        """Rewrites points for already-completed chunks with the current payload schema.

        Points keep their IDs and vectors, so this overwrites them in place.
        Chunk and document statuses are not changed.

        Returns:
            Number of chunks rewritten.
        """
        chunk_rows = self.db.get_chunks(Status.PROCESSING_COMPLETED)
        count = sum(len(chunk_ids) for chunk_ids, _ in self._upsert_chunks(chunk_rows))
        logger.info(f"Backfilled payloads for {count} chunks.")
        return count

    def replace_document_points(self, document_id: int, chunk_rows: Sequence[ChunkModel]) -> list[int]:
        """Replaces a document's chunks: upserts the new ones, then deletes the rest.

        Upserting first means searches keep finding the document while the
        replacement runs. Stale chunks are deleted only once every new chunk
        has been upserted, so a failed replacement never removes the document.

        Args:
            document_id: Document being replaced.
            chunk_rows: The document's new, embedded chunks.

        Returns:
            IDs of the chunks that were upserted.

        Raises:
            ValueError: If ``chunk_rows`` is empty, contains a chunk from
                another document, or contains a chunk without a bytes embedding.
            RuntimeError: If the upserted chunks differ from ``chunk_rows``; the
                stale chunks are then left in place.
        """
        if not chunk_rows:
            raise ValueError("Replacement requires at least one chunk; use delete_document_points instead")
        if any(row.DocumentId != document_id for row in chunk_rows):
            raise ValueError(f"All chunks must belong to DocumentId {document_id}")
        unembedded = [row.ChunkId for row in chunk_rows if not isinstance(row.Embedding, bytes)]
        if unembedded:
            raise ValueError(f"Chunks {unembedded} have no bytes embedding; replacement aborted")
        chunk_ids = [chunk_id for ids, _ in self._upsert_chunks(chunk_rows) for chunk_id in ids]
        if set(chunk_ids) != {row.ChunkId for row in chunk_rows}:
            raise RuntimeError(f"Upserted chunks {sorted(set(chunk_ids))} do not match the replacement for "
                               f"DocumentId {document_id}; stale chunks were not deleted")
        self.delete_document_points(document_id, keep_chunk_ids=chunk_ids)
        return chunk_ids

    def delete_document_points(self, document_id: int, keep_chunk_ids: Optional[Sequence[int]] = None) -> None:
        """Deletes a text document's chunk points, and its supplemental point when fully removed.

        Args:
            document_id: Text document whose points are deleted.
            keep_chunk_ids: Chunk IDs to keep. None removes the whole document,
                including its supplemental point. A list keeps those chunks and
                the supplemental point, which is how a replacement drops stale
                chunks.
        """
        self.client.delete(
            collection_name=TEXT_COLLECTION,
            points_selector=models.FilterSelector(
                filter=models.Filter(
                    must=[models.FieldCondition(key="document_id", match=models.MatchValue(value=document_id))],
                    must_not=[models.HasIdCondition(has_id=list(keep_chunk_ids))] if keep_chunk_ids else None,
                )
            ),
            wait=True,
        )
        if keep_chunk_ids is None:
            self.client.delete(
                collection_name=SUPPLEMENTAL_DOCUMENTS_COLLECTION,
                points_selector=models.PointIdsList(points=[document_id]),
                wait=True,
            )

    def _upsert_chunks(self, chunk_rows: Sequence[ChunkModel]) -> Iterator[tuple[list[int], set[int]]]:
        """Upserts supplemental points, then chunk points in batches, yielding after each batch.

        Supplemental points go first so a reader never sees a chunk whose
        forms are missing. Chunks without a bytes embedding are skipped with a warning.
        This is a generator: nothing is written until the caller iterates it.

        Args:
            chunk_rows: Chunks to upsert.

        Yields:
            For each written batch, its chunk IDs and the document IDs they
            belong to.
        """
        embedded = [row for row in chunk_rows if isinstance(row.Embedding, bytes)]
        if len(embedded) != len(chunk_rows):
            logger.warning(f"Skipping {len(chunk_rows) - len(embedded)} chunks without an embedding.")
        if not embedded:
            return
        documents = self.db.get_document_by_id(sorted({row.DocumentId for row in embedded}))
        self._upsert_forms(documents)
        for start in range(0, len(embedded), UPSERT_BATCH_SIZE):
            batch = embedded[start:start + UPSERT_BATCH_SIZE]
            points = [
                models.PointStruct(
                    id=row.ChunkId,
                    vector={TEXT_VECTOR: np.frombuffer(row.Embedding, dtype=np.float32).tolist()},
                    payload=build_chunk_payload(row, documents.get(row.DocumentId)),
                )
                for row in batch
            ]
            self.client.upsert(collection_name=TEXT_COLLECTION, points=points, wait=True)
            yield [row.ChunkId for row in batch], {row.DocumentId for row in batch}

    def _upsert_forms(self, documents: dict[int, Optional[DocumentModel]]) -> None:
        """Upserts one vectorless supplemental point per text document, holding its forms.

        Args:
            documents: Text documents keyed by ID, as returned by
                ``DocumentDatabase.get_document_by_id``. None entries are skipped.
        """
        found = [document for document in documents.values() if document is not None]
        if not found:
            return
        forms_by_document: dict[int, list[FormModel]] = {}
        for form in self.db.get_forms_by_document_id([document.DocumentId for document in found]):
            forms_by_document.setdefault(form.DocumentId, []).append(form)
        points = [
            models.PointStruct(
                id=document.DocumentId,
                vector={},
                payload=build_supplemental_payload(document, forms_by_document.get(document.DocumentId, [])),
            )
            for document in found
        ]
        self.client.upsert(collection_name=SUPPLEMENTAL_DOCUMENTS_COLLECTION, points=points, wait=True)


class QdrantReader:
    """Searches chunks and fetches documents.

    Requires a key with read access. Queries are encoded with the configured
    embedding model, which must match the model used to embed chunks.
    """

    def __init__(self, url: Optional[str] = None, api_key: Optional[str] = None):
        """Connects to Qdrant with the read key and loads the query encoder.

        Args:
            url: Qdrant server URL, or None to use config.
            api_key: Read key, or None to read it from the environment.

        Raises:
            MissingApiKeyException: If no read key is available.
        """
        self.client = _connect(url, _api_key(api_key, READ_KEY_ENV))
        embedding_model = get_config().get_config_value("models", "embedding_model")
        self.encoder = SentenceTransformer(embedding_model, device=get_device())

    def search(self, query: str, top_k: int = 10) -> list[models.ScoredPoint]:
        """Finds the chunks closest to a query.

        Errors are logged and produce an empty list. Device memory is freed on
        every path.

        Args:
            query: Natural-language question.
            top_k: Maximum number of chunks to return.

        Returns:
            Scored points with their payloads, best match first. Empty if the
            text collection does not exist or the search failed.
        """
        try:
            if not self.client.collection_exists(collection_name=TEXT_COLLECTION):
                logger.warning(f"Collection '{TEXT_COLLECTION}' does not exist.")
                return []
            return self.client.query_points(
                collection_name=TEXT_COLLECTION,
                query=self.encoder.encode(query).tolist(),
                using=TEXT_VECTOR,
                limit=top_k,
                with_payload=True,
            ).points
        except Exception as e:
            logger.error(f"Error in search: {e}")
            return []
        finally:
            clean_device_memory()

    def get_supplemental_documents(self, document_ids: Sequence[int]) -> dict[int, Optional[dict[str, Any]]]:
        """Fetches the supplemental payloads (forms) for text documents by ID.

        Args:
            document_ids: Text documents whose forms are fetched.

        Returns:
            Payloads keyed by document ID, in the order requested. IDs with no
            supplemental point map to None.
        """
        records = self.client.retrieve(collection_name=SUPPLEMENTAL_DOCUMENTS_COLLECTION, ids=list(document_ids), with_payload=True)
        found = {record.id: record.payload for record in records}
        return {document_id: found.get(document_id) for document_id in document_ids}

