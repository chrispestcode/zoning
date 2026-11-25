import unittest
from unittest.mock import AsyncMock, MagicMock

from qdrant_client import models

from backend import QueryRequest, search_documents
from qdrant import QdrantReader
from content_generator import ContentGenerator


def hit(chunk_id, document_id, text):
    """Builds a search hit with the payload fields the endpoint reads.

    Args:
        chunk_id: Chunk ID and point ID.
        document_id: Parent document.
        text: Chunk text sent to the answer generator.

    Returns:
        A ``ScoredPoint`` as ``QdrantReader.search`` returns it.

    Example:
        Two hits from the same document::

            self.reader.search.return_value = [hit(10, 1, "first"), hit(11, 1, "second")]
    """
    return models.ScoredPoint(
        id=chunk_id, version=0, score=0.9,
        payload={"chunk_id": chunk_id, "document_id": document_id, "chunk_text": text},
    )


def document_payload(document_id, file_name, forms=()):
    """Builds a stored document payload as ``QdrantReader.get_documents`` returns it.

    Args:
        document_id: Document ID.
        file_name: File name.
        forms: Stored form dicts, see ``stored_form``.

    Returns:
        The document payload dict.

    Example:
        A document with one form::

            self.reader.get_documents.return_value = {1: document_payload(1, "one.pdf", [stored_form(5, 1)])}
    """
    return {"document_id": document_id, "file_name": file_name, "document_type": "PDF", "forms": list(forms)}


def stored_form(form_id, document_id):
    """Builds a form as stored in a document payload, with snake_case keys.

    Args:
        form_id: Form ID.
        document_id: Document the form belongs to.

    Returns:
        The stored form dict.

    Example:
        Paired with ``response_form`` to check key renaming::

            document_payload(1, "one.pdf", [stored_form(5, 1)])
    """
    return {
        "form_id": form_id, "document_id": document_id, "form_title": f"Form {form_id}",
        "form_text": "form text", "page_no": 2, "base64_encoding": "data:image/png;base64,AAAA",
    }


def response_form(form_id, document_id):
    """Builds the form the endpoint should return for ``stored_form``, with PascalCase keys.

    Args:
        form_id: Form ID.
        document_id: Document the form belongs to.

    Returns:
        The form dict the frontend reads.

    Example:
        Expected ``query_forms`` for a document with one form::

            "query_forms": [response_form(5, 1)]
    """
    return {
        "FormId": form_id, "DocumentId": document_id, "FormTitle": f"Form {form_id}",
        "FormText": "form text", "PageNo": 2, "Base64Encoding": "data:image/png;base64,AAAA",
    }


class SearchEndpointTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.reader = MagicMock(spec=QdrantReader)
        self.generator = MagicMock(spec=ContentGenerator)
        self.generator.get_chunk_response = AsyncMock(return_value={"text_response": "answer"})

    async def _search(self, query="setback rules"):
        """Calls the endpoint with the test's mocked reader and generator.

        Args:
            query: Query text.

        Returns:
            The endpoint's response dict.
        """
        return await search_documents(QueryRequest(query=query), reader=self.reader, generator=self.generator)

    async def test_search_documents(self):
        # (case, hits, stored documents, expected response)
        test_cases = [
            [
                "builds response from payloads",
                [hit(10, 1, "first"), hit(11, 2, "second"), hit(12, 1, "third")],
                {1: document_payload(1, "one.pdf", [stored_form(5, 1)]), 2: document_payload(2, "two.pdf")},
                {
                    "text_response": {"text_response": "answer"},
                    "query_documents": {
                        1: {"DocumentId": 1, "FileName": "one.pdf", "DocumentType": "PDF"},
                        2: {"DocumentId": 2, "FileName": "two.pdf", "DocumentType": "PDF"},
                    },
                    "query_forms": [response_form(5, 1)],
                },
            ],
            [
                "missing document is None and adds no forms",
                [hit(10, 1, "first"), hit(11, 3, "second")],
                {1: document_payload(1, "one.pdf", [stored_form(5, 1)]), 3: None},
                {
                    "text_response": {"text_response": "answer"},
                    "query_documents": {
                        1: {"DocumentId": 1, "FileName": "one.pdf", "DocumentType": "PDF"},
                        3: None,
                    },
                    "query_forms": [response_form(5, 1)],
                },
            ],
            ["no hits returns empty response", [], {}, {}],
        ]

        for case, hits, documents, expected_response in test_cases:
            with self.subTest(case=case):
                self.reader.reset_mock(return_value=True, side_effect=True)
                self.generator.get_chunk_response.reset_mock()
                self.reader.search.return_value = hits
                self.reader.get_documents.return_value = documents

                result = await self._search()

                self.assertEqual(result, {"response": expected_response})
                self.reader.search.assert_called_once_with("setback rules")
                if hits:
                    self.generator.get_chunk_response.assert_awaited_once_with(
                        "setback rules", [h.payload["chunk_text"] for h in hits]
                    )
                    self.reader.get_documents.assert_called_once_with(list(documents))
                else:
                    self.generator.get_chunk_response.assert_not_awaited()
                    self.reader.get_documents.assert_not_called()

    async def test_document_ids_deduplicated_in_hit_order(self):
        self.reader.search.return_value = [hit(10, 2, "a"), hit(11, 1, "b"), hit(12, 2, "c")]
        self.reader.get_documents.return_value = {2: None, 1: None}

        await self._search()

        self.reader.get_documents.assert_called_once_with([2, 1])


if __name__ == "__main__":
    unittest.main()
