import argparse
import cProfile
import os
import pstats
from pathlib import Path
from typing import Optional, Sequence

from pipeline.chunker import Chunker
from pipeline.embedding import Embedder
from pipeline.parser import PdfParser
from qdrant import QdrantWriter
from utils.load_config import get_config
from utils.utils import _initialize_logger

logger = _initialize_logger()

STEP_ORDER = ("parse", "chunk", "embed", "upsert")


def collect_pdf_files(corpus_directory: Path) -> list[str]:
    """Lists every PDF under a directory, recursively, in sorted order.

    Args:
        corpus_directory: Directory to search.

    Returns:
        Paths of files whose extension is ``.pdf`` in any case.

    Raises:
        FileNotFoundError: If ``corpus_directory`` is not a directory.
    """
    if not corpus_directory.is_dir():
        raise FileNotFoundError(f"Corpus directory not found: {corpus_directory}")
    return sorted(
        str(Path(root) / name)
        for root, _, files in os.walk(corpus_directory)
        for name in files
        if name.lower().endswith(".pdf")
    )


def parse_documents() -> None:
    """Parses every PDF in the configured corpus and stores the results.

    Raises:
        FileNotFoundError: If the configured corpus directory does not exist.
    """
    files = collect_pdf_files(get_config().get_config_path("paths", "data"))
    parser = PdfParser()
    for file in files:
        try:
            parser.process_pdf(file)
        except:
            logger.error(f"Error processing {file}")


def chunk_documents() -> None:
    """Splits parsed documents that have not been chunked yet."""
    Chunker().chunk_documents_from_db()


def embed_chunks() -> None:
    """Embeds chunks that have not been embedded yet."""
    Embedder().process_incomplete_chunks()


def upsert_chunks() -> None:
    """Creates any missing collections and upserts embedded chunks.

    Raises:
        RuntimeError: If the upsert reports a failure.
    """
    writer = QdrantWriter()
    writer.initialize_collections()
    if not writer.upsert_data():
        raise RuntimeError("Qdrant upsert failed")


STEPS = {
    "parse": parse_documents,
    "chunk": chunk_documents,
    "embed": embed_chunks,
    "upsert": upsert_chunks,
}


def run_pipeline(steps: Sequence[str]) -> None:
    """Runs the selected pipeline steps in pipeline order.

    Steps always run in ``STEP_ORDER`` regardless of the order given, so each
    step sees the output of the one before it.

    Args:
        steps: Names of the steps to run.
    """
    for name in STEP_ORDER:
        if name in steps:
            STEPS[name]()
            logger.info(f"{name.upper()} COMPLETE")


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    """Parses command-line options.

    Args:
        argv: Arguments to parse, or None to read ``sys.argv``.

    Returns:
        Namespace with ``steps`` (list of step names) and ``profile`` (output
        path or None).
    """
    parser = argparse.ArgumentParser(description="Run the document ingestion pipeline.")
    parser.add_argument("--steps", nargs="+", choices=STEP_ORDER, default=list(STEP_ORDER),
                        help="Steps to run. Defaults to all of them.")
    parser.add_argument("--profile", type=Path, help="Write cProfile stats to this file.")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    """Runs the pipeline from the command line, optionally under the profiler.

    Args:
        argv: Arguments to parse, or None to read ``sys.argv``.
    """
    args = parse_args(argv)
    if args.profile is None:
        run_pipeline(args.steps)
        return
    with cProfile.Profile() as profile:
        run_pipeline(args.steps)
    stats = pstats.Stats(profile).sort_stats(pstats.SortKey.TIME)
    stats.print_stats(20)
    args.profile.parent.mkdir(parents=True, exist_ok=True)
    stats.dump_stats(args.profile)


if __name__ == "__main__":
    main()
