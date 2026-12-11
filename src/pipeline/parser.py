import gc
import os
import re
import time
from pathlib import Path

import torch
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.document_converter import DocumentConverter, PdfFormatOption
from loguru import logger
from tqdm import tqdm

from dao.document_database import DocumentDatabase
from utils.device import get_device
from utils.load_config import get_config


class InvalidFileException(Exception):
    def __init__(self, file_path, msg):
        Exception.__init__(self, f"Invalid file path: {file_path}. {msg}")

class InvalidDocumentException(Exception):
    def __init__(self, document_name, document_id=None):
        Exception.__init__(self, f"[document id: {document_id}] Invalid document: {document_name}")

class ModelInitializationError(Exception):
   pass

class PdfParser:

    IMAGE_RESOLUTION_SCALE = 2.0
    output = Path("/home/tchrisp/logs/results.log")

    # Initialize PDFParser.device
    device = get_device()

    def __init__(self):
        self._initialize_models()
        self.db = DocumentDatabase()
        self.config = get_config()
        pipeline_options = PdfPipelineOptions(do_ocr=False)
        pipeline_options.images_scale = PdfParser.IMAGE_RESOLUTION_SCALE
        pipeline_options.generate_page_images = True
        pipeline_options.generate_picture_images = True
        self.doc_converter = DocumentConverter(
            format_options={
                InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options)
            }
        )


    def _clean_cuda(self):
        """Clean CUDA memory"""
        gc.collect()
        torch.cuda.empty_cache()
        if torch.cuda.is_available():
            torch.cuda.synchronize()

    def _initialize_models(self):
        """Initialize models with memory optimizations"""
        try:
            logger.info("Models initialized successfully")
        except Exception as e:
            logger.error(f"Error initializing models: {e}")
            raise ModelInitializationError()
        finally:
            self._clean_cuda()

    def _is_file_path_valid(self, file_path: str) -> Path:
        base_dir = self.config.get_config_value("paths", "data")

        file_path = file_path.replace("\\", "/").lstrip("/")
        if (Path(file_path).suffix.lower() != ".pdf"
                or not Path(file_path).suffix):
            raise InvalidFileException(file_path, "File type is not supported.")
        file_stem = Path(file_path).stem

        has_only_valid_chars = bool(re.match(r"^[a-zA-Z0-9][a-zA-Z0-9 _–—.,()-]*$", file_stem))
        if not has_only_valid_chars:
            raise InvalidFileException(file_path, "Only alphanumeric, whitespace, and select special characters are permitted:"
                                                  "\n such as: - _ – . — . , ( ) \n")

        if Path(file_stem).name != file_stem:
            raise InvalidFileException(file_path, "Error with file stem during path resolution")

        base = Path(base_dir).resolve()
        target = Path(file_path).resolve()

        if target.is_relative_to(base) and target != base:
            return target
        raise InvalidFileException(target, f"Error during file resolution: Target file path is not relative to {base}.")

    def get_document_data(self, file_path: str) -> dict | None:
        self._clean_cuda()
        DOCUMENT_TYPE = "PDF"
        """Process text with memory optimization."""
        file_path = self._is_file_path_valid(file_path)
        filename = Path(file_path).stem
        if self.db.is_file_processed(filename):
            logger.debug(f"File '{filename}' is already processed.")
            return {
                'filename': filename,
                'document_type': DOCUMENT_TYPE,
                'document': None }

        start_time = time.time()
        converted_document = self.doc_converter.convert(file_path)
        filename = converted_document.input.file.stem

        document_data = {
            'filename': filename,
            'document_type': DOCUMENT_TYPE,
            'document': converted_document.document
        }

        logger.debug(f"Processed file '{filename}' in {time.time() - start_time:.2f} seconds")
        return document_data

    def process_pdf(self, file_path: str, opts: dict[str, bool] | None = None ) -> int | None:
        """Process a document, ensuring document_id exists before storing tables/images."""
        start_time = time.time()
        filename_for_logging = Path(file_path).stem
        document_data = self.get_document_data(file_path)
        if not document_data:
            logger.debug(f'Document could not be processed: {filename_for_logging}')
            raise InvalidDocumentException(file_path)
        
        document_id = self.db.insert_document(document_data)
        log_ctx = logger.bind(filename=filename_for_logging, document_id=document_id) #noqa: Needed for sub-element processing
        if document_id == -1:
            logger.error(f"Failed to store document text or get document_id for {filename_for_logging}. Skipping image and table storage.")
            raise InvalidDocumentException(filename_for_logging, document_id)
        log_ctx.info(f"Successfully stored text and obtained document_id {document_id}.")
        log_ctx.info(f"Document processing completed: {time.time() - start_time:.2f} seconds")
        return document_id

