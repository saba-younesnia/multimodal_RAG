"""
Pipeline for document ingestion and preprocessing in a RAG system.

## Why is this pipeline needed?

In RAG systems, raw content such as PDF documents needs to be converted
into smaller, clean, and usable chunks. This is necessary because:

1. Language models cannot efficiently work directly with large documents.
2. Relevant text needs to be stored as smaller chunks so it can later be
   indexed, searched, and retrieved.
3. We need to know which document and page each chunk came from to preserve
   traceability.
4. Documents should be processed once and the output stored in a lightweight
   format such as JSON so it can be loaded again in later stages.

## Pipeline stages:

1. Load documents
2. Chunk text with overlap
3. Detect chunk language
4. Remove duplicate chunks
5. Add metadata
6. Save the output to JSON
"""

import json
import uuid
import logging
from pathlib import Path
import sys
from typing import List, Dict

from langdetect import detect

project_root = Path(__file__).parent.parent.parent
sys.path.append(str(project_root))

from src.ingestion.pdf_loader import load_pdf
from src.ingestion.chunking import chunk_text

# Configure logging to make the pipeline execution visible

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)


class IngestionPipeline:
    """
    Main pipeline for document ingestion and preprocessing.

    Why this class exists
    ---------------------
    This class provides a single entry point for the ingestion workflow:
    - Prevents the chunking process from being duplicated across the codebase.
    - Keeps the processing flow consistent and predictable.
    - Makes it easier to test, extend, and manage different processing versions.

    Parameters
    ----------
    chunk_method: str
        Chunking strategy to use, such as recursive. Different chunking
        strategies can be selected depending on the document and use case.

    max_length: int
        Maximum chunk length. Keeping chunks within a reasonable size helps
        avoid unnecessarily large inputs for downstream models.

    overlap: int
        Number of overlapping characters between chunks. Overlap helps
        preserve context across chunk boundaries.

    output_file: str
        Name of the output JSON file. Keeping the output path configurable
        allows different processing runs to use different data versions.
    """

    def __init__(
        self,
        chunk_method: str = "recursive",
        max_length: int = 500,
        overlap: int = 50,
        output_file: str = "chunks1.json",
    ):

        self.chunk_method = chunk_method
        self.max_length = max_length
        self.overlap = overlap
        self.output_file = output_file

    def run(self, input_paths: List[Path]) -> List[Dict]:
        """
        Run the complete ingestion pipeline from start to finish.

        Why this function matters
        --------------------------
        This function orchestrates the complete workflow. It determines:
        - Which documents should be processed
        - How the output should be built
        - Which metadata should be stored with each chunk
        - Which content should be filtered or cleaned

        Input
        -----
        input_paths: List[Path]
            Paths to the files that should be processed.

        Output
        ------
        List[Dict]
            Final list of chunks together with their metadata.
        """

        logging.info("Starting ingestion pipeline")

        all_chunks: List[Dict] = []
        chunk_id: int = 1

        # Keep track of processed chunks to avoid storing duplicate content.
        # Real-world PDFs can contain repeated text in multiple locations.
        seen_texts: set = set()

        for path in input_paths:

            logging.info(f"Processing file: {path}")

            # Each document receives a unique identifier to preserve traceability.
            # This allows each chunk to be linked back to its source document.
            document_id = str(uuid.uuid4())

            # Load the document and extract its content page by page.
            documents = load_pdf(str(path))

            for doc in documents:

                text: str = doc["text"]
                page: int = doc["page"]
                source: str = doc["source"]

                # Split the page content into chunks.
                chunks = chunk_text(
                    text,
                    method=self.chunk_method,
                    max_length=self.max_length,
                    overlap=self.overlap,
                )

                for chunk in chunks:

                    # Skip duplicate chunks to avoid repeated content in the output.
                    # Some PDFs contain identical text in multiple places.
                    if chunk in seen_texts:
                        continue

                    seen_texts.add(chunk)

                    # Detect the language of the current chunk.
                    try:
                        language = detect(chunk)
                    except:
                        language = "unknown"

                    # Build the chunk record with its associated metadata.
                    chunk_obj = {
                        "id": chunk_id,             # Unique chunk identifier
                        "text": chunk,              # Chunk content
                        "page": page,               # Source page number
                        "source": source,           # Original file path
                        "language": language,       # Detected chunk language
                        "document_id": document_id, # Source document identifier
                    }

                    all_chunks.append(chunk_obj)
                    chunk_id += 1

        # Save all processed chunks to a JSON file.
        self._save_to_json(all_chunks)

        logging.info(
            f"Ingestion completed - total chunks: {len(all_chunks)}"
        )

        return all_chunks

    def _save_to_json(self, chunks: List[Dict]) -> None:
        """
        Save processed chunks to a JSON file.

        Why this is kept separate
        --------------------------
        Output serialization is a part of the pipeline that may need to
        change independently over time. Keeping it separate makes testing,
        maintenance, and future extensions easier.
        """

        logging.info(f"Saving chunks to file: {self.output_file}")

        with open(self.output_file, "w", encoding="utf-8") as f:
            json.dump(chunks, f, ensure_ascii=False, indent=2)
