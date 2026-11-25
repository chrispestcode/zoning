import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, call, patch

import main
from main import STEP_ORDER, collect_pdf_files, parse_args, run_pipeline


def make_corpus(root, relative_paths):
    """Creates empty files under a directory to stand in for a corpus.

    Args:
        root: Directory to create the files in.
        relative_paths: File paths relative to ``root``; parent folders are created.

    Returns:
        ``root`` as a ``Path``.
    """
    root = Path(root)
    for relative_path in relative_paths:
        path = root / relative_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    return root


class CollectPdfFilesTest(unittest.TestCase):
    def test_collect_pdf_files(self):
        # (case, files in corpus, expected relative paths)
        test_cases = [
            ["finds pdfs recursively", ["b.pdf", "appendix/a.pdf"], ["appendix/a.pdf", "b.pdf"]],
            ["extension is case-insensitive", ["UPPER.PDF", "mixed.Pdf"], ["UPPER.PDF", "mixed.Pdf"]],
            ["ignores other files", ["a.pdf", "notes.txt", "a.pdf.bak", "pdf"], ["a.pdf"]],
            ["empty corpus", [], []],
        ]

        for case, files, expected_result in test_cases:
            with self.subTest(case=case):
                with tempfile.TemporaryDirectory() as tmp_dir:
                    corpus = make_corpus(tmp_dir, files)

                    result = collect_pdf_files(corpus)

                    self.assertEqual(result, [str(corpus / path) for path in expected_result])

    def test_missing_directory_raises(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            with self.assertRaisesRegex(FileNotFoundError, "Corpus directory not found"):
                collect_pdf_files(Path(tmp_dir) / "missing")


class StepTest(unittest.TestCase):
    @patch("main.PdfParser")
    @patch("main.collect_pdf_files", return_value=["/corpus/a.pdf", "/corpus/b.pdf"])
    @patch("main.get_config")
    def test_parse_documents(self, mock_get_config, mock_collect, mock_parser_class):
        mock_get_config.return_value.get_config_path.return_value = Path("/corpus")

        main.parse_documents()

        mock_get_config.return_value.get_config_path.assert_called_once_with("paths", "data")
        mock_collect.assert_called_once_with(Path("/corpus"))
        self.assertEqual(
            mock_parser_class.return_value.process_pdf.call_args_list,
            [call("/corpus/a.pdf"), call("/corpus/b.pdf")],
        )

    @patch("main.PdfParser")
    @patch("main.collect_pdf_files", side_effect=FileNotFoundError("Corpus directory not found"))
    @patch("main.get_config")
    def test_parse_documents_missing_corpus(self, mock_get_config, mock_collect, mock_parser_class):
        with self.assertRaises(FileNotFoundError):
            main.parse_documents()

        mock_parser_class.assert_not_called()

    @patch("main.QdrantWriter")
    def test_upsert_chunks(self, mock_writer_class):
        mock_writer = mock_writer_class.return_value

        # (case, upsert result, expected exception)
        test_cases = [
            ["succeeds", True, None],
            ["failed upsert raises", False, RuntimeError],
        ]

        for case, upsert_result, exception in test_cases:
            with self.subTest(case=case):
                mock_writer.reset_mock()
                mock_writer.upsert_data.return_value = upsert_result

                if exception:
                    with self.assertRaises(exception):
                        main.upsert_chunks()
                else:
                    main.upsert_chunks()

                self.assertEqual([name for name, _, _ in mock_writer.mock_calls],
                                 ["initialize_collections", "upsert_data"])

    @patch("main.Chunker")
    def test_chunk_documents(self, mock_chunker_class):
        main.chunk_documents()

        mock_chunker_class.return_value.chunk_documents_from_db.assert_called_once_with()

    @patch("main.Embedder")
    def test_embed_chunks(self, mock_embedder_class):
        main.embed_chunks()

        mock_embedder_class.return_value.process_incomplete_chunks.assert_called_once_with()


class RunPipelineTest(unittest.TestCase):
    def setUp(self):
        self.steps = MagicMock()
        patcher = patch.dict(main.STEPS, {name: getattr(self.steps, name) for name in STEP_ORDER})
        self.addCleanup(patcher.stop)
        patcher.start()

    def test_run_pipeline(self):
        # (case, requested steps, expected steps run)
        test_cases = [
            ["all steps", list(STEP_ORDER), list(STEP_ORDER)],
            ["runs in pipeline order", ["upsert", "parse"], ["parse", "upsert"]],
            ["single step", ["embed"], ["embed"]],
            ["no steps", [], []],
        ]

        for case, requested, expected_steps in test_cases:
            with self.subTest(case=case):
                self.steps.reset_mock()

                run_pipeline(requested)

                self.assertEqual([name for name, _, _ in self.steps.mock_calls], expected_steps)

    def test_failed_step_stops_pipeline(self):
        self.steps.chunk.side_effect = RuntimeError("chunking failed")

        with self.assertRaises(RuntimeError):
            run_pipeline(list(STEP_ORDER))

        self.assertEqual([name for name, _, _ in self.steps.mock_calls], ["parse", "chunk"])


class ArgumentTest(unittest.TestCase):
    def test_parse_args(self):
        # (case, argv, expected steps, expected profile)
        test_cases = [
            ["defaults to every step", [], list(STEP_ORDER), None],
            ["selects steps", ["--steps", "embed", "upsert"], ["embed", "upsert"], None],
            ["profile path", ["--profile", "logs/run.prof"], list(STEP_ORDER), Path("logs/run.prof")],
        ]

        for case, argv, expected_steps, expected_profile in test_cases:
            with self.subTest(case=case):
                args = parse_args(argv)

                self.assertEqual(args.steps, expected_steps)
                self.assertEqual(args.profile, expected_profile)

    def test_unknown_step_rejected(self):
        with patch("sys.stderr"):
            with self.assertRaises(SystemExit):
                parse_args(["--steps", "generate"])


class MainTest(unittest.TestCase):
    @patch("main.run_pipeline")
    def test_main_without_profile(self, mock_run_pipeline):
        main.main(["--steps", "chunk"])

        mock_run_pipeline.assert_called_once_with(["chunk"])

    @patch("main.pstats.Stats.print_stats")
    @patch("main.run_pipeline")
    def test_main_with_profile_writes_stats(self, mock_run_pipeline, mock_print_stats):
        with tempfile.TemporaryDirectory() as tmp_dir:
            output = Path(tmp_dir) / "nested" / "run.prof"

            main.main(["--steps", "parse", "--profile", str(output)])

            mock_run_pipeline.assert_called_once_with(["parse"])
            self.assertTrue(output.is_file())


if __name__ == "__main__":
    unittest.main()
