"""
This module implements three main approaches for splitting text into
manageable chunks. Chunking is a critical step in RAG-based systems.

Features:
- Sentence-based chunking
- Paragraph-based chunking
- Recursive chunking with overlap support
- Simple language detection
- Compatible with ingestion pipelines
"""

from __future__ import annotations
from typing import List


# =============================================================================
# Sentence Chunking
# =============================================================================


class SentenceChunker:
    """
    Splits text based on sentences.
    """

    @staticmethod
    def split(text: str) -> List[str]:
        import re

        sentences = re.split(r"(?<=[.!?؟])\s+", text)
        return [s.strip() for s in sentences if len(s.strip()) > 2]


# =============================================================================
# Paragraph Chunking
# =============================================================================


class ParagraphChunker:
    """
    Splits text based on paragraphs separated by empty lines.
    """

    @staticmethod
    def split(text: str) -> List[str]:
        paragraphs = text.split("\n\n")
        return [p.strip() for p in paragraphs if len(p.strip()) > 0]


# =============================================================================
# Recursive Chunker + Overlap (LangChain-Style)
# =============================================================================


class RecursiveChunker:
    """
    RecursiveChunker
    ----------------
    Performs hierarchical text splitting to create smaller chunks
    while supporting overlap between consecutive chunks.
    """

    def __init__(self, max_length: int = 500, overlap: int = 50):
        self.max_length = max_length
        self.overlap = overlap

        # Delimiters are ordered from larger structural boundaries to smaller ones
        self.delimiters = ["\n\n", "\n", ". ", " "]

    # -------------------------------------------------------------------------

    def split(self, text: str) -> List[str]:
        """
        Performs recursive splitting and applies overlap between chunks.
        """
        chunks = self._recursive_split(text, self.delimiters)
        return self._apply_overlap(chunks)

    # -------------------------------------------------------------------------

    def _recursive_split(self, text: str, delimiters: List[str]) -> List[str]:
        """
        Implements the core recursive splitting logic.
        """

        # Return immediately if the text is already within the desired size
        if len(text) <= self.max_length:
            return [text.strip()]

        # If no delimiters remain, perform a hard split as a fallback
        if not delimiters:
            parts = [
                text[i: i + self.max_length]
                for i in range(0, len(text), self.max_length)
            ]
            return [p.strip() for p in parts]

        delimiter = delimiters[0]
        parts = text.split(delimiter)

        # If this delimiter does not split the text, try the next one
        if len(parts) == 1:
            return self._recursive_split(text, delimiters[1:])

        # Apply recursive splitting to each part
        final_chunks = []
        for part in parts:
            if len(part) > self.max_length:
                final_chunks.extend(
                    self._recursive_split(part, delimiters[1:])
                )
            else:
                final_chunks.append(part.strip())

        return final_chunks

    # -------------------------------------------------------------------------

    def _apply_overlap(self, chunks: List[str]) -> List[str]:
        """
        Applies overlap between consecutive chunks.

        Example:
        If chunks = [A, B, C]
        and overlap = 50:

        Output:
        [A, A[-50:] + B, B[-50:] + C]
        """

        if not chunks:
            return chunks

        overlapped = [chunks[0]]

        for i in range(1, len(chunks)):
            prev = overlapped[-1]
            curr = chunks[i]

            # Take the last characters from the previous chunk
            overlap_text = (
                prev[-self.overlap:] if len(prev) > self.overlap else prev
            )

            merged = overlap_text + curr
            overlapped.append(merged)

        return overlapped


# =============================================================================
# Language Detection
# =============================================================================


def detect_language(text: str) -> str:
    """
    Performs simple language detection.
    """

    persian_chars = set("آابپتثجچحخدذرزسشصضطظعغفقکگلمنوهی۱۲۳۴۵۶۷۸۹۰")

    if any(c in persian_chars for c in text):
        return "fa"

    return "en"


# =============================================================================
# Public API
# =============================================================================


def chunk_text(
    text: str,
    method: str = "sentence",
    max_length: int = 500,
    overlap: int = 50,
) -> List[str]:
    """
    Main entry point for the chunking system.

    method:
        sentence  -> Sentence-based splitting
        paragraph -> Paragraph-based splitting
        recursive -> Advanced recursive splitting with overlap
    """

    _ = detect_language(text)  # Reserved for metadata and pipeline integration

    if method == "sentence":
        return SentenceChunker.split(text)

    if method == "paragraph":
        return ParagraphChunker.split(text)

    if method == "recursive":
        chunker = RecursiveChunker(max_length=max_length, overlap=overlap)
        return chunker.split(text)

    raise ValueError(f"Unknown chunking method: {method}")