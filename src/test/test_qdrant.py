import os
import unittest
from unittest.mock import call, patch

import numpy as np
from qdrant_client import models

from models.contracts import ChunkModel, DocumentModel, FormModel, Status
from qdrant import (
    SUPPLEMENTAL_DOCUMENTS_COLLECTION,
    READ_KEY_ENV,
    TEXT_COLLECTION,
    TEXT_VECTOR,
    WRITE_KEY_ENV,
    MissingApiKeyException,
    QdrantReader,
    QdrantWriter,
    build_chunk_payload,
    build_supplemental_payload,
)

DUMMY_QDRANT_URL = "http://qdrant.test:6333"
TIMESTAMP = "2024-01-01 12:00:00.000"


def embedding_bytes(*values):
    """Packs values as float32 bytes, the stored embedding format.

    Args:
        *values: Vector components.

    Returns:
        Raw float32 bytes.

    Example:
        Building a chunk whose decoded vector is known exactly::

            make_chunk(10, embedding=embedding_bytes(0.25, -0.5, 1.0))
    """
    return np.array(values, dtype=np.float32).tobytes()


def make_chunk(chunk_id, document_id=1, text="chunk text", embedding=None):
    """Builds an embedded chunk row as returned by the database.

    Args:
        chunk_id: Chunk primary key, also the Qdrant point ID.
        document_id: Parent document.
        text: Chunk text stored in the payload.
        embedding: Embedding bytes, or None for a default two-value vector.

    Returns:
        A ``ChunkModel`` with status ``EMBEDDING_COMPLETED``.

    Example:
        Two chunks from different documents for a batching test::

            self.mock_db.get_chunks.return_value = [make_chunk(10, 1), make_chunk(11, 2)]
    """
    return ChunkModel(
        ChunkId=chunk_id, DocumentId=document_id, ChunkText=text,
        Embedding=embedding if embedding is not None else embedding_bytes(0.1, 0.2),
        CreatedAt=TIMESTAMP, UpdatedAt=TIMESTAMP, Status="EMBEDDING_COMPLETED",
    )


def unembedded_chunk(chunk_id, embedding, document_id=1):
    """Builds a chunk row whose embedding is missing or not stored as bytes.

    Args:
        chunk_id: Chunk primary key.
        embedding: The invalid embedding value, such as None or a string.
        document_id: Parent document.

    Returns:
        A ``ChunkModel`` like ``make_chunk`` but with ``embedding`` in place.

    Example:
        A replacement that must be refused before anything is written::

            self.writer.replace_document_points(1, [unembedded_chunk(20, "not bytes")])
    """
    chunk = make_chunk(chunk_id, document_id)
    chunk.Embedding = embedding
    return chunk


def make_document(document_id, file_name="example.pdf"):
    """Builds a document row as returned by ``get_document_by_id``.

    Args:
        document_id: Document primary key.
        file_name: File name stored in payloads.

    Returns:
        A ``DocumentModel`` with full text set, for checking what payloads include.

    Example:
        Stubbing the database lookup the writer makes before upserting::

            self.mock_db.get_document_by_id.return_value = {1: make_document(1, "one.pdf")}
    """
    return DocumentModel(
        DocumentId=document_id, FileName=file_name, DocumentType="PDF", PlainTextContent="full text",
        CreatedAt=TIMESTAMP, UpdatedAt=TIMESTAMP, Status="EMBEDDING_COMPLETED",
    )


def make_form(form_id, document_id=1, title="Form A"):
    """Builds a form row as returned by ``get_forms_by_document_id``.

    Args:
        form_id: Form primary key.
        document_id: Document the form belongs to.
        title: Form title.

    Returns:
        A ``FormModel`` with string fields; tests set bytes on it to check decoding.

    Example:
        Giving document 1 one form::

            self.mock_db.get_forms_by_document_id.return_value = [make_form(5, document_id=1)]
    """
    return FormModel(
        FormId=form_id, DocumentId=document_id, Base64Encoding="data:image/png;base64,AAAA",
        FormText="form text", FormTitle=title, PageNo=3,
        CreatedAt=TIMESTAMP, UpdatedAt=TIMESTAMP, Status="NOT_STARTED",
    )


def form_payload(form_id, document_id=1, title="Form A"):
    """Returns the payload entry expected for a form built by ``make_form``.

    Args:
        form_id: Form primary key.
        document_id: Document the form belongs to.
        title: Form title.

    Returns:
        The snake_case form dict stored in a supplemental payload.

    Example:
        Spelling out the expected forms of a supplemental payload::

            self.assertEqual(payload["forms"], [form_payload(5)])
    """
    return {
        "form_id": form_id, "document_id": document_id, "form_title": title, "form_text": "form text",
        "page_no": 3, "base64_encoding": "data:image/png;base64,AAAA",
    }


def chunk_point(chunk, document):
    """Returns the point the writer should upsert for a chunk.

    Args:
        chunk: Chunk being upserted.
        document: Its parent document, or None if missing.

    Returns:
        A ``PointStruct`` with the decoded vector and the chunk payload.

    Example:
        Comparing a full upsert call::

            call(collection_name=TEXT_COLLECTION, points=[chunk_point(chunk, document)], wait=True)
    """
    return models.PointStruct(
        id=chunk.ChunkId,
        vector={TEXT_VECTOR: np.frombuffer(chunk.Embedding, dtype=np.float32).tolist()},
        payload=build_chunk_payload(chunk, document),
    )


def document_filter(document_id, keep_chunk_ids=None):
    """Returns the selector the writer should use to delete a document's chunks.

    Args:
        document_id: Document whose chunks are deleted.
        keep_chunk_ids: Chunk IDs excluded from the delete, or None.

    Returns:
        A ``FilterSelector`` matching the document's chunks minus the kept ones.

    Example:
        Checking a replacement deleted only the stale chunks::

            self.mock_client.delete.assert_called_once_with(
                collection_name=TEXT_COLLECTION, points_selector=document_filter(1, [20, 21]), wait=True
            )
    """
    return models.FilterSelector(
        filter=models.Filter(
            must=[models.FieldCondition(key="document_id", match=models.MatchValue(value=document_id))],
            must_not=[models.HasIdCondition(has_id=keep_chunk_ids)] if keep_chunk_ids else None,
        )
    )


class PayloadTest(unittest.TestCase):
    def test_build_chunk_payload(self):
        chunk = make_chunk(10, document_id=1, text="mary had a little lamb")

        # (case, document, expected payload)
        test_cases = [
            [
                "includes document fields",
                make_document(1, "zoning.pdf"),
                {"type": "chunk", "chunk_id": 10, "document_id": 1, "chunk_text": "mary had a little lamb",
                 "file_name": "zoning.pdf", "document_type": "PDF"},
            ],
            [
                "missing document leaves document fields empty",
                None,
                {"type": "chunk", "chunk_id": 10, "document_id": 1, "chunk_text": "mary had a little lamb",
                 "file_name": None, "document_type": None},
            ],
        ]

        for case, document, expected_result in test_cases:
            with self.subTest(case=case):
                self.assertEqual(build_chunk_payload(chunk, document), expected_result)

    def test_build_supplemental_payload(self):
        document = make_document(1, "zoning.pdf")
        bytes_form = make_form(5, title="Form A")
        bytes_form.FormTitle = b"Form A"
        bytes_form.FormText = b"form text"

        # (case, forms, expected forms in payload)
        test_cases = [
            ["includes forms", [make_form(5), make_form(6, title="Form B")],
             [form_payload(5), form_payload(6, title="Form B")]],
            ["decodes byte fields", [bytes_form], [form_payload(5)]],
            ["no forms", [], []],
        ]

        for case, forms, expected_forms in test_cases:
            with self.subTest(case=case):
                self.assertEqual(
                    build_supplemental_payload(document, forms),
                    {"document_id": 1, "file_name": "zoning.pdf", "document_type": "PDF", "forms": expected_forms},
                )

    def test_supplemental_payload_excludes_full_text(self):
        payload = build_supplemental_payload(make_document(1), [])

        self.assertNotIn("PlainTextContent", payload)
        self.assertNotIn("plain_text_content", payload)


class ApiKeyTest(unittest.TestCase):
    @patch("qdrant.get_device", return_value="cpu")
    @patch("qdrant.get_config")
    @patch("qdrant.SentenceTransformer")
    @patch("qdrant.DocumentDatabase")
    @patch("qdrant.get_qdrant_host", return_value=DUMMY_QDRANT_URL)
    @patch("qdrant.QdrantClient")
    def test_client_uses_role_key(self, mock_client_class, *_):
        both_keys = {WRITE_KEY_ENV: "write-key", READ_KEY_ENV: "read-key"}

        # (case, class, environment, api_key argument, expected key)
        test_cases = [
            ["writer reads write key", QdrantWriter, both_keys, None, "write-key"],
            ["reader reads read key", QdrantReader, both_keys, None, "read-key"],
            ["writer argument overrides environment", QdrantWriter, both_keys, "explicit", "explicit"],
            ["reader argument overrides environment", QdrantReader, both_keys, "explicit", "explicit"],
        ]

        for case, client_class, environment, api_key, expected_key in test_cases:
            with self.subTest(case=case):
                mock_client_class.reset_mock()
                with patch.dict(os.environ, environment, clear=True):
                    client_class(api_key=api_key)

                mock_client_class.assert_called_once_with(
                    url=DUMMY_QDRANT_URL, api_key=expected_key, timeout=3600, prefer_grpc=False
                )

    @patch("qdrant.get_device", return_value="cpu")
    @patch("qdrant.get_config")
    @patch("qdrant.SentenceTransformer")
    @patch("qdrant.DocumentDatabase")
    @patch("qdrant.QdrantClient")
    def test_missing_key_raises(self, mock_client_class, *_):
        # (case, class, environment, expected variable in message)
        test_cases = [
            ["writer without any key", QdrantWriter, {}, WRITE_KEY_ENV],
            ["reader without any key", QdrantReader, {}, READ_KEY_ENV],
            ["writer ignores read key", QdrantWriter, {READ_KEY_ENV: "read-key"}, WRITE_KEY_ENV],
            ["reader ignores write key", QdrantReader, {WRITE_KEY_ENV: "write-key"}, READ_KEY_ENV],
            ["writer rejects empty key", QdrantWriter, {WRITE_KEY_ENV: ""}, WRITE_KEY_ENV],
        ]

        for case, client_class, environment, expected_variable in test_cases:
            with self.subTest(case=case):
                mock_client_class.reset_mock()
                with patch.dict(os.environ, environment, clear=True):
                    with self.assertRaisesRegex(MissingApiKeyException, expected_variable):
                        client_class()

                mock_client_class.assert_not_called()


class QdrantWriterTest(unittest.TestCase):
    @patch("qdrant.get_qdrant_host", return_value=DUMMY_QDRANT_URL)
    @patch("qdrant.DocumentDatabase")
    @patch("qdrant.QdrantClient")
    def setUp(self, mock_client_class, mock_db_class, mock_get_host):
        self.mock_client = mock_client_class.return_value
        self.mock_db = mock_db_class.return_value
        self.mock_db_class = mock_db_class
        with patch.dict(os.environ, {WRITE_KEY_ENV: "write-key"}, clear=True):
            self.writer = QdrantWriter()

        self.document_1 = make_document(1, "one.pdf")
        self.document_2 = make_document(2, "two.pdf")
        self.mock_db.get_document_by_id.return_value = {1: self.document_1, 2: self.document_2}
        self.mock_db.get_forms_by_document_id.return_value = [make_form(5, document_id=1)]

    def _client_calls(self):
        """Lists the client calls made so far as (method, collection) pairs.

        Returns:
            One tuple per call, in order, with the collection or None.
        """
        return [(name, kwargs.get("collection_name")) for name, _, kwargs in self.mock_client.mock_calls]

    def test_init_opens_database_without_creating_tables(self):
        self.mock_db_class.assert_called_once_with(initialize_tables=False)

    def test_initialize_collections(self):
        # (case, existing collections, expected created collections)
        test_cases = [
            ["creates every missing collection", set(), [TEXT_COLLECTION, "images", "tables", SUPPLEMENTAL_DOCUMENTS_COLLECTION]],
            ["skips existing collections", {TEXT_COLLECTION, "images", "tables"}, [SUPPLEMENTAL_DOCUMENTS_COLLECTION]],
            ["nothing to create", {TEXT_COLLECTION, "images", "tables", SUPPLEMENTAL_DOCUMENTS_COLLECTION}, []],
        ]

        for case, existing, expected_created in test_cases:
            with self.subTest(case=case):
                self.mock_client.reset_mock(return_value=True, side_effect=True)
                self.mock_client.collection_exists.side_effect = lambda collection_name: collection_name in existing

                self.writer.initialize_collections()

                created = [kwargs["collection_name"] for kwargs in
                           (c.kwargs for c in self.mock_client.create_collection.call_args_list)]
                self.assertEqual(created, expected_created)
                self.mock_client.create_payload_index.assert_called_once_with(
                    collection_name=TEXT_COLLECTION,
                    field_name="document_id",
                    field_schema=models.PayloadSchemaType.INTEGER,
                )

    def test_initialize_collections_vector_configs(self):
        self.mock_client.collection_exists.return_value = False

        self.writer.initialize_collections()

        configs = {c.kwargs["collection_name"]: c.kwargs["vectors_config"]
                   for c in self.mock_client.create_collection.call_args_list}
        self.assertEqual(
            configs[TEXT_COLLECTION],
            {TEXT_VECTOR: models.VectorParams(size=1024, distance=models.Distance.COSINE)},
        )
        self.assertIsNone(configs[SUPPLEMENTAL_DOCUMENTS_COLLECTION])

    @patch("qdrant.UPSERT_BATCH_SIZE", 2)
    def test_upsert_data(self):
        chunks = [make_chunk(10, 1), make_chunk(11, 1), make_chunk(12, 2)]

        self.mock_db.get_chunks.return_value = chunks
        self.mock_db.complete_documents.return_value = [1, 2]

        result = self.writer.upsert_data()

        self.assertTrue(result)
        self.mock_db.get_chunks.assert_called_once_with(Status.EMBEDDING_COMPLETED)
        self.mock_db.get_document_by_id.assert_called_once_with([1, 2])
        self.assertEqual(
            self.mock_client.upsert.call_args_list,
            [
                call(collection_name=SUPPLEMENTAL_DOCUMENTS_COLLECTION, points=[
                    models.PointStruct(id=1, vector={}, payload=build_supplemental_payload(
                        self.document_1, [make_form(5, document_id=1)])),
                    models.PointStruct(id=2, vector={}, payload=build_supplemental_payload(self.document_2, [])),
                ], wait=True),
                call(collection_name=TEXT_COLLECTION,
                     points=[chunk_point(chunks[0], self.document_1), chunk_point(chunks[1], self.document_1)],
                     wait=True),
                call(collection_name=TEXT_COLLECTION, points=[chunk_point(chunks[2], self.document_2)], wait=True),
            ],
        )
        self.assertEqual(
            self.mock_db.update_chunk_status.call_args_list,
            [call([10, 11], Status.PROCESSING_COMPLETED), call([12], Status.PROCESSING_COMPLETED)],
        )
        self.mock_db.complete_documents.assert_called_once_with([1, 2])

    def test_upsert_data_decodes_float32_vectors(self):
        self.mock_db.get_chunks.return_value = [make_chunk(10, 1, embedding=embedding_bytes(0.25, -0.5, 1.0))]

        self.writer.upsert_data()

        point = self.mock_client.upsert.call_args_list[-1].kwargs["points"][0]
        self.assertEqual(point.vector, {TEXT_VECTOR: [0.25, -0.5, 1.0]})

    def test_upsert_data_skips_chunks(self):
        no_embedding = make_chunk(11, 1)
        no_embedding.Embedding = None
        string_embedding = make_chunk(12, 1)
        string_embedding.Embedding = "not bytes"

        # (case, chunks, expected upserted chunk ids)
        test_cases = [
            ["skips chunk without embedding", [make_chunk(10, 1), no_embedding], [10]],
            ["skips non-bytes embedding", [make_chunk(10, 1), string_embedding], [10]],
            ["nothing embedded", [no_embedding], []],
            ["no chunks", [], []],
        ]

        for case, chunks, expected_ids in test_cases:
            with self.subTest(case=case):
                self.mock_client.reset_mock(return_value=True, side_effect=True)
                self.mock_db.reset_mock()
                self.mock_db.get_chunks.return_value = chunks

                self.assertTrue(self.writer.upsert_data())

                upserted = [point.id for c in self.mock_client.upsert.call_args_list
                            if c.kwargs["collection_name"] == TEXT_COLLECTION for point in c.kwargs["points"]]
                self.assertEqual(upserted, expected_ids)
                if not expected_ids:
                    self.mock_client.upsert.assert_not_called()
                    self.mock_db.update_chunk_status.assert_not_called()

    def test_upsert_data_documents_before_chunks(self):
        self.mock_db.get_chunks.return_value = [make_chunk(10, 1)]

        self.writer.upsert_data()

        self.assertEqual(
            [entry for entry in self._client_calls() if entry[0] == "upsert"],
            [("upsert", SUPPLEMENTAL_DOCUMENTS_COLLECTION), ("upsert", TEXT_COLLECTION)],
        )

    def test_upsert_data_missing_document(self):
        chunk = make_chunk(10, 3)
        self.mock_db.get_chunks.return_value = [chunk]
        self.mock_db.get_document_by_id.return_value = {3: None}

        self.writer.upsert_data()

        self.mock_db.get_forms_by_document_id.assert_not_called()
        self.mock_client.upsert.assert_called_once_with(
            collection_name=TEXT_COLLECTION, points=[chunk_point(chunk, None)], wait=True
        )

    def test_upsert_data_failure_returns_false(self):
        self.mock_db.get_chunks.return_value = [make_chunk(10, 1)]
        self.mock_client.upsert.side_effect = RuntimeError("forbidden")

        self.assertFalse(self.writer.upsert_data())
        self.mock_db.update_chunk_status.assert_not_called()
        self.mock_db.complete_documents.assert_not_called()

    def test_backfill_payloads(self):
        chunks = [make_chunk(10, 1), make_chunk(11, 2)]
        self.mock_db.get_chunks.return_value = chunks

        result = self.writer.backfill_payloads()

        self.assertEqual(result, 2)
        self.mock_db.get_chunks.assert_called_once_with(Status.PROCESSING_COMPLETED)
        self.mock_client.upsert.assert_any_call(
            collection_name=TEXT_COLLECTION,
            points=[chunk_point(chunks[0], self.document_1), chunk_point(chunks[1], self.document_2)],
            wait=True,
        )
        self.mock_db.update_chunk_status.assert_not_called()
        self.mock_db.complete_documents.assert_not_called()

    def test_delete_document_points(self):
        # (case, keep chunk ids, expected delete calls)
        test_cases = [
            [
                "deletes chunks and document",
                None,
                [
                    call(collection_name=TEXT_COLLECTION, points_selector=document_filter(1), wait=True),
                    call(collection_name=SUPPLEMENTAL_DOCUMENTS_COLLECTION,
                         points_selector=models.PointIdsList(points=[1]), wait=True),
                ],
            ],
            [
                "keeps listed chunks and the document",
                [20, 21],
                [call(collection_name=TEXT_COLLECTION, points_selector=document_filter(1, [20, 21]), wait=True)],
            ],
        ]

        for case, keep_chunk_ids, expected_calls in test_cases:
            with self.subTest(case=case):
                self.mock_client.reset_mock()

                self.writer.delete_document_points(1, keep_chunk_ids=keep_chunk_ids)

                self.assertEqual(self.mock_client.delete.call_args_list, expected_calls)

    def test_replace_document_points(self):
        new_chunks = [make_chunk(20, 1), make_chunk(21, 1)]
        self.mock_db.get_document_by_id.return_value = {1: self.document_1}

        result = self.writer.replace_document_points(1, new_chunks)

        self.assertEqual(result, [20, 21])
        self.assertEqual(
            self._client_calls(),
            [("upsert", SUPPLEMENTAL_DOCUMENTS_COLLECTION), ("upsert", TEXT_COLLECTION), ("delete", TEXT_COLLECTION)],
        )
        self.mock_client.delete.assert_called_once_with(
            collection_name=TEXT_COLLECTION, points_selector=document_filter(1, [20, 21]), wait=True
        )
        self.mock_db.update_chunk_status.assert_not_called()

    def test_replace_document_points_rejects_invalid_chunks(self):
        # (case, chunks, expected message)
        test_cases = [
            ["no chunks", [], "at least one chunk"],
            ["chunk from another document", [make_chunk(20, 1), make_chunk(21, 2)], "DocumentId 1"],
            ["chunk without embedding", [make_chunk(20, 1), unembedded_chunk(21, None)], r"\[21\]"],
            ["chunk with non-bytes embedding", [unembedded_chunk(20, "not bytes")], r"\[20\]"],
        ]

        for case, chunks, expected_message in test_cases:
            with self.subTest(case=case):
                self.mock_client.reset_mock()

                with self.assertRaisesRegex(ValueError, expected_message):
                    self.writer.replace_document_points(1, chunks)

                self.mock_client.upsert.assert_not_called()
                self.mock_client.delete.assert_not_called()

    def test_replace_document_points_incomplete_upsert_skips_delete(self):
        chunks = [make_chunk(20, 1), make_chunk(21, 1)]

        with patch.object(self.writer, "_upsert_chunks", return_value=iter([([20], {1})])):
            with self.assertRaisesRegex(RuntimeError, "stale chunks were not deleted"):
                self.writer.replace_document_points(1, chunks)

        self.mock_client.delete.assert_not_called()

    def test_replace_document_points_upsert_failure_skips_delete(self):
        self.mock_client.upsert.side_effect = RuntimeError("forbidden")

        with self.assertRaises(RuntimeError):
            self.writer.replace_document_points(1, [make_chunk(20, 1)])

        self.mock_client.delete.assert_not_called()


class QdrantReaderTest(unittest.TestCase):
    @patch("qdrant.get_device", return_value="mps")
    @patch("qdrant.get_config")
    @patch("qdrant.SentenceTransformer")
    @patch("qdrant.get_qdrant_host", return_value=DUMMY_QDRANT_URL)
    @patch("qdrant.QdrantClient")
    def setUp(self, mock_client_class, mock_get_host, mock_sentence_transformer, mock_get_config, mock_get_device):
        self.mock_client = mock_client_class.return_value
        self.mock_sentence_transformer = mock_sentence_transformer
        self.mock_encoder = mock_sentence_transformer.return_value
        self.mock_config = mock_get_config.return_value
        self.mock_config.get_config_value.return_value = "test-embedding-model"
        with patch.dict(os.environ, {READ_KEY_ENV: "read-key"}, clear=True):
            self.reader = QdrantReader()

        self.mock_clean_device_memory = self._start_patch("qdrant.clean_device_memory")

    def _start_patch(self, target, **kwargs):
        """Starts a patch that stays active for the whole test and stops on cleanup.

        Used for objects the code looks up during the test, not in ``__init__``,
        because decorator patches on ``setUp`` end when ``setUp`` returns.

        Args:
            target: Dotted path of the object to patch.
            **kwargs: Passed through to ``patch``.

        Returns:
            The started mock.
        """
        patcher = patch(target, **kwargs)
        self.addCleanup(patcher.stop)
        return patcher.start()

    def test_init_loads_configured_model(self):
        self.mock_config.get_config_value.assert_called_once_with("models", "embedding_model")
        self.mock_sentence_transformer.assert_called_once_with("test-embedding-model", device="mps")

    def test_search(self):
        points = [models.ScoredPoint(id=10, version=0, score=0.9, payload={"chunk_id": 10})]

        # (case, collection exists, query side effect, expected result, expect query)
        test_cases = [
            ["returns points", True, None, points, True],
            ["missing collection returns empty", False, None, [], False],
            ["client error returns empty", True, RuntimeError("forbidden"), [], True],
        ]

        for case, exists, query_error, expected_result, expect_query in test_cases:
            with self.subTest(case=case):
                self.mock_client.reset_mock(return_value=True, side_effect=True)
                self.mock_encoder.reset_mock(return_value=True, side_effect=True)
                self.mock_clean_device_memory.reset_mock()
                self.mock_client.collection_exists.return_value = exists
                self.mock_client.query_points.return_value.points = points
                self.mock_client.query_points.side_effect = query_error
                self.mock_encoder.encode.return_value = np.array([0.5, 0.25])

                result = self.reader.search("setback rules", top_k=5)

                self.assertEqual(result, expected_result)
                self.mock_client.collection_exists.assert_called_once_with(collection_name=TEXT_COLLECTION)
                if expect_query:
                    self.mock_encoder.encode.assert_called_once_with("setback rules")
                    self.mock_client.query_points.assert_called_once_with(
                        collection_name=TEXT_COLLECTION, query=[0.5, 0.25], using=TEXT_VECTOR,
                        limit=5, with_payload=True,
                    )
                else:
                    self.mock_client.query_points.assert_not_called()
                self.mock_clean_device_memory.assert_called_once()

    def test_reader_never_writes(self):
        self.mock_client.collection_exists.return_value = True
        self.mock_encoder.encode.return_value = np.array([0.5])
        self.mock_client.retrieve.return_value = []

        self.reader.search("query")
        self.reader.get_supplemental_documents([1])

        called = {name.split(".")[0] for name, _, _ in self.mock_client.mock_calls}
        self.assertLessEqual(called, {"collection_exists", "query_points", "retrieve"})

    def test_get_supplemental_documents(self):
        payload_1 = {"document_id": 1, "file_name": "one.pdf", "document_type": "PDF", "forms": []}
        payload_2 = {"document_id": 2, "file_name": "two.pdf", "document_type": "PDF", "forms": []}

        # (case, requested ids, stored records, expected result)
        test_cases = [
            [
                "keeps requested order",
                [2, 1],
                [models.Record(id=1, payload=payload_1), models.Record(id=2, payload=payload_2)],
                {2: payload_2, 1: payload_1},
            ],
            ["missing document is None", [1, 3], [models.Record(id=1, payload=payload_1)], {1: payload_1, 3: None}],
            ["no ids", [], [], {}],
        ]

        for case, document_ids, records, expected_result in test_cases:
            with self.subTest(case=case):
                self.mock_client.reset_mock(return_value=True, side_effect=True)
                self.mock_client.retrieve.return_value = records

                result = self.reader.get_supplemental_documents(document_ids)

                self.assertEqual(result, expected_result)
                self.assertEqual(list(result), document_ids)
                self.mock_client.retrieve.assert_called_once_with(
                    collection_name=SUPPLEMENTAL_DOCUMENTS_COLLECTION, ids=document_ids, with_payload=True
                )


if __name__ == "__main__":
    unittest.main()
