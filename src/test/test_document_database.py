import tempfile
import unittest
from unittest.mock import patch
from dao.document_database import DocumentDatabase, InvalidPathException
from pathlib import Path

class TestDocumentDatabase(unittest.TestCase):
    @patch.object(DocumentDatabase, "create_tables")
    @patch("dao.document_database.Path.exists", return_value=True)
    @patch("dao.document_database.get_config")
    def test_init_default_config_path_valid(self, mock_get_config, mock_exists, mock_create_tables):

        with tempfile.TemporaryDirectory() as tmp_dir:
            new_file_path = Path(tmp_dir) / "test.db"
            new_file_path.touch()
            mock_config = mock_get_config.return_value
            mock_config.get_config_path.return_value = new_file_path

            db = DocumentDatabase(None, True)

            self.assertEqual(db.db_name, new_file_path.as_posix())
            mock_config.get_config_path.assert_called_once_with("paths", "database")
            self.assertIsNone(db._transaction_conn)
            mock_exists.assert_called_once()
            mock_create_tables.assert_called_once()

    @patch.object(DocumentDatabase, "create_tables")
    @patch("dao.document_database.Path.exists", return_value=False)
    @patch("dao.document_database.get_config")
    def test_init_invalid_path_raises_exception(self, mock_get_config, mock_exists, mock_create_tables):

        mock_config = mock_get_config.return_value
        mock_config.get_config_path.return_value = Path("/bad/path.db")

        with self.assertRaisesRegex(InvalidPathException, "Invalid path provided for database"):
            DocumentDatabase()

        mock_create_tables.assert_not_called()

    @patch.object(DocumentDatabase, "create_tables")
    @patch("dao.document_database.get_config")
    def test_init_with_explicit_db_name_no_tables(self, mock_get_config, mock_create_tables):
        db = DocumentDatabase(db_name="/custom/my.db", initialize_tables=False)

        self.assertEqual(db.db_name, "/custom/my.db")
        mock_get_config.assert_not_called()
        mock_create_tables.assert_not_called()

# get_connection
# transaction
# _in_transaction
# create_tables
# is_file_processed
# insert_document
# insert_chunks
# insert_images
# insert_table_data
# insert_form_data
# insert_metadata
# insert_derivatives
# insert_qa_pairs
# get_derivatives_by_document_id
# get_derivatives
# get_random_derivatives
# get_qa_pairs
# get_documents
# get_images_not_completed
# get_tables_not_completed
# get_forms_not_completed
# get_document_by_id
# get_chunks
# get_chunks_by_document_id
# get_unique_chunk_ids_from_derivatives
# is_document_generated
# get_images
# get_forms
# get_forms_by_document_id
# get_tables
# get_chunks_by_ids
# _record_failed_ids
# get_image_by_id
# get_table_by_id
# get_form_by_id
# get_metadata
# get_metadata_by_document_id
# insert_embedding_by_chunk_id
# update_document_status
# complete_documents
# update_chunk_status
# update_form_status
# update_image_status
# update_table_status

# test plan
'''
per table:
validate input shape
validate failures
validate process -> existence of table, inserting, getting, inserting (idempotency), updates, delete
validate drop-proof
validate sql injection proof
validate db connection integrity
validate output shape

per db:
validate cascading deletes
validate joins


'''