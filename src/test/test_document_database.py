import tempfile
import unittest
from unittest.mock import patch
from dao.document_database import DocumentDatabase, InvalidPathException
from pathlib import Path

class TestDocumentDatabase(unittest.TestCase):
    @patch.object(DocumentDatabase, "create_tables")
    @patch("dao.document_database.get_config")
    def test_init_default_config_path_valid(self, mock_get_config, mock_create_tables):

        with tempfile.TemporaryDirectory() as tmp_dir:
            new_file_path = Path(tmp_dir) / "test.db"
            mock_config = mock_get_config.return_value
            mock_config.get_config_path.return_value = new_file_path

            with patch("dao.document_database.PROJECT_ROOT", Path(tmp_dir)):
                db = DocumentDatabase(None, True)

            self.assertEqual(db.db_name, new_file_path.resolve().as_posix())
            mock_config.get_config_path.assert_called_once_with("paths", "database")
            self.assertIsNone(db._transaction_conn)
            mock_create_tables.assert_called_once()

    @patch.object(DocumentDatabase, "create_tables")
    @patch("dao.document_database.get_config")
    def test_init_invalid_path_raises_exception(self, mock_get_config, mock_create_tables):

        mock_config = mock_get_config.return_value
        mock_config.get_config_path.return_value = Path("/bad/path.db")

        with tempfile.TemporaryDirectory() as tmp_dir:
            with patch("dao.document_database.PROJECT_ROOT", Path(tmp_dir)):
                with self.assertRaisesRegex(InvalidPathException, "Invalid path provided for database"):
                    DocumentDatabase()

        mock_create_tables.assert_not_called()

    @patch.object(DocumentDatabase, "create_tables")
    @patch("dao.document_database.get_config")
    def test_init_path_escaping_project_root_raises_exception(self, mock_get_config, mock_create_tables):

        with tempfile.TemporaryDirectory() as tmp_dir:
            mock_config = mock_get_config.return_value
            mock_config.get_config_path.return_value = Path(tmp_dir) / ".." / "outside.db"

            with patch("dao.document_database.PROJECT_ROOT", Path(tmp_dir)):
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
