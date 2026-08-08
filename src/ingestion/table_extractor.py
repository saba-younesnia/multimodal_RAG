"""
Extract and structure tables from PDF documents.

In a MultiModal RAG system, tables are stored in three parallel formats:
  1. DataFrame     → numerical processing
  2. Markdown      → LLM input and chunking
  3. Text summary  → embedding and semantic search
"""

import pdfplumber
import pandas as pd
import json
import re
from pathlib import Path
from typing import List, Dict, Optional, Any


class TableExtractor:
    """
    Extract tables from PDF documents in a format suitable for a RAG pipeline.

    Each extracted table contains:
        {
            "table_id":  "doc_p3_t1",
            "page":      3,
            "dataframe": pd.DataFrame,
            "markdown":  "| Col1 | Col2 |\\n|------|------|\\n...",
            "summary":   "This table contains 5 rows and 3 columns...",
            "metadata":  { "rows": 5, "cols": 3, "columns": [...] }
        }
    """

    # ──────────────────────────────────────────────
    # Main extraction
    # ──────────────────────────────────────────────

    def extract_tables(
        self,
        pdf_path: str,
        doc_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        Extract all tables from a PDF file.

        Args:
            pdf_path : Path to the PDF file
            doc_id   : Document identifier (defaults to the file name without extension)

        Returns:
            A list of dictionaries, each representing an extracted table.
        """

        pdf_path = str(pdf_path)
        doc_id = doc_id or Path(pdf_path).stem

        tables: List[Dict[str, Any]] = []

        with pdfplumber.open(pdf_path) as pdf:
            for page_num, page in enumerate(pdf.pages, start=1):
                raw_tables = page.extract_tables()

                if not raw_tables:
                    continue

                for table_idx, raw_table in enumerate(raw_tables, start=1):
                    result = self._process_single_table(
                        raw_table=raw_table,
                        page_num=page_num,
                        table_idx=table_idx,
                        doc_id=doc_id,
                    )

                    if result is not None:
                        tables.append(result)
                        print(
                            f"  ✅ page {page_num} | table {table_idx} "
                            f"({result['metadata']['rows']} row × "
                            f"{result['metadata']['cols']} column)"
                        )

        print(f"\n🎉 Number of extracted tables: {len(tables)}")
        return tables

    # ──────────────────────────────────────────────
    # Process a single table
    # ──────────────────────────────────────────────

    def _process_single_table(
        self,
        raw_table: List[List[Optional[str]]],
        page_num: int,
        table_idx: int,
        doc_id: str,
    ) -> Optional[Dict[str, Any]]:
        """
        Convert a raw pdfplumber table into a complete RAG-ready structure.

        Returns None if the table is empty.
        """

        df = self._raw_to_dataframe(raw_table)

        if df is None or df.empty:
            return None

        table_id = f"{doc_id}_p{page_num}_t{table_idx}"
        markdown = self.table_to_markdown(df)
        summary = self.generate_table_summary(df, page_num=page_num)

        return {
            "table_id":  table_id,
            "page":      page_num,
            "dataframe": df,
            "markdown":  markdown,
            "summary":   summary,
            "metadata": {
                "rows":    len(df),
                "cols":    len(df.columns),
                "columns": list(df.columns),
                "doc_id":  doc_id,
            },
        }

    # ──────────────────────────────────────────────
    # Convert pdfplumber output to a DataFrame
    # ──────────────────────────────────────────────

    def _raw_to_dataframe(
        self,
        raw_table: List[List[Optional[str]]],
    ) -> Optional[pd.DataFrame]:
        """
        Convert a nested pdfplumber table into a cleaned DataFrame.

        - Treats the first row as the header
        - Replaces None cells with empty strings
        - Removes completely empty rows and columns
        - Fixes empty or duplicate column names
        """

        if not raw_table or len(raw_table) < 2:
            return None

        # Replace None values with empty strings
        cleaned = [
            [cell.strip() if isinstance(cell, str) else "" for cell in row]
            for row in raw_table
        ]

        header = cleaned[0]
        rows = cleaned[1:]

        # Build the DataFrame
        df = pd.DataFrame(rows, columns=header)

        # Remove completely empty rows and columns
        df.replace("", pd.NA, inplace=True)
        df.dropna(axis=0, how="all", inplace=True)
        df.dropna(axis=1, how="all", inplace=True)
        df.fillna("", inplace=True)
        df.reset_index(drop=True, inplace=True)

        if df.empty:
            return None

        # Fix empty or duplicate column names
        df.columns = self._fix_column_names(list(df.columns))

        return df

    @staticmethod
    def _fix_column_names(columns: List[str]) -> List[str]:
        """
        Fix empty column names (col_0, col_1, ...) and handle duplicates.
        """

        seen: Dict[str, int] = {}
        fixed = []

        for i, col in enumerate(columns):
            col = col.strip() if col.strip() else f"col_{i}"

            if col in seen:
                seen[col] += 1
                col = f"{col}_{seen[col]}"
            else:
                seen[col] = 0

            fixed.append(col)

        return fixed

    # ──────────────────────────────────────────────
    # Convert to Markdown
    # ──────────────────────────────────────────────

    def table_to_markdown(self, df: pd.DataFrame) -> str:
        """
        Convert a DataFrame to standard Markdown format.

        Example output:
            | Name  | Age | City  |
            |-------|-----|-------|
            | Ali   | 25  | Tehran|
            | Sara  | 30  | Mashhad|
        """

        if df.empty:
            return ""

        # Calculate the width of each column for alignment
        col_widths = {
            col: max(len(str(col)), df[col].astype(str).str.len().max())
            for col in df.columns
        }

        def fmt(value: Any, width: int) -> str:
            return str(value).ljust(width)

        # Header
        header = "| " + " | ".join(
            fmt(col, col_widths[col]) for col in df.columns
        ) + " |"

        # Separator
        separator = "| " + " | ".join(
            "-" * col_widths[col] for col in df.columns
        ) + " |"

        # Rows
        rows = []
        for _, row in df.iterrows():
            line = "| " + " | ".join(
                fmt(row[col], col_widths[col]) for col in df.columns
            ) + " |"
            rows.append(line)

        return "\n".join([header, separator] + rows)

    # ──────────────────────────────────────────────
    # Generate text summary for embeddings
    # ──────────────────────────────────────────────

    def generate_table_summary(
        self,
        df: pd.DataFrame,
        page_num: Optional[int] = None,
    ) -> str:
        """
        Generate a text summary of a table for embedding in the vector store.

        Summary structure:
          - Table dimensions
          - Column names
          - Sample values from each column (up to 3 unique values)
        """

        if df.empty:
            return "table is empty."

        num_rows = len(df)
        num_cols = len(df.columns)
        col_names = "، ".join(f'«{c}»' for c in df.columns)

        page_info = f" in page {page_num}" if page_num else ""

        lines = [
            f"This table{page_info} contains {num_rows} rows and {num_cols} columns.",
            f"The columns are: {col_names}.",
        ]

        # Collect sample values for each column
        col_samples = []
        for col in df.columns:
            unique_vals = (
                df[col]
                .replace("", pd.NA)
                .dropna()
                .astype(str)
                .unique()
                .tolist()
            )
            samples = unique_vals[:3]
            if samples:
                col_samples.append(
                    f"«{col}» (example: {', '.join(samples)})"
                )

        if col_samples:
            lines.append("samples — " + "؛ ".join(col_samples) + ".")

        return " ".join(lines)

    # ──────────────────────────────────────────────
    # Save extracted tables for the RAG pipeline
    # ──────────────────────────────────────────────

    def save_tables(
        self,
        tables: List[Dict[str, Any]],
        output_dir: str = "data/extracted_tables",
    ) -> None:
        """
        Save tables in three parallel formats:
          <output_dir>/
            csv/      ← DataFrame (numerical processing)
            markdown/ ← .md file (LLM input)
            json/     ← metadata + summary (vector store)
        """

        base = Path(output_dir)
        (base / "csv").mkdir(parents=True, exist_ok=True)
        (base / "markdown").mkdir(parents=True, exist_ok=True)
        (base / "json").mkdir(parents=True, exist_ok=True)

        for table in tables:
            tid = table["table_id"]

            # 1) CSV
            csv_path = base / "csv" / f"{tid}.csv"
            table["dataframe"].to_csv(csv_path, index=False, encoding="utf-8-sig")

            # 2) Markdown
            md_path = base / "markdown" / f"{tid}.md"
            md_content = (
                f"<!-- table_id: {tid} | page: {table['page']} -->\n\n"
                f"{table['markdown']}\n\n"
                f"**summary** {table['summary']}\n"
            )
            md_path.write_text(md_content, encoding="utf-8")

            # 3) JSON (for the vector store — without the DataFrame)
            json_path = base / "json" / f"{tid}.json"
            json_record = {
                "table_id": tid,
                "page":     table["page"],
                "markdown": table["markdown"],
                "summary":  table["summary"],
                "metadata": table["metadata"],
            }
            json_path.write_text(
                json.dumps(json_record, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )

            print(f"  💾 Saved: {tid}")

        print(f"\n✅ Saved {len(tables)} tables to {output_dir}.")

    # ──────────────────────────────────────────────
    # Prepare chunks for the vector store
    # ──────────────────────────────────────────────

    def to_rag_chunks(
        self,
        tables: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """
        Convert extracted tables into chunks ready for embedding.

        Each chunk contains:
          - text    : markdown + summary (content to embed)
          - metadata: source information for retrieval
        """

        chunks = []
        for table in tables:
            chunk = {
                "text": (
                    f"{table['markdown']}\n\n"
                    f"summary: {table['summary']}"
                ),
                "metadata": {
                    **table["metadata"],
                    "table_id": table["table_id"],
                    "page":     table["page"],
                    "type":     "table",
                },
            }
            chunks.append(chunk)
        return chunks


# ──────────────────────────────────────────────────────
# Example usage
# ──────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys

    pdf_file = sys.argv[1] if len(sys.argv) > 1 else "sample.pdf"

    extractor = TableExtractor()

    print(f"📄 Processing: {pdf_file}\n")
    tables = extractor.extract_tables(pdf_file, doc_id="sample")

    if tables:
        # Display the first table
        first = tables[0]
        print("\n─── First table ───")
        print(first["markdown"])
        print(f"\n📝 Summary: {first['summary']}")

        # Save all extracted tables
        extractor.save_tables(tables, output_dir="./extracted_tables")

        # Build chunks for the RAG pipeline
        chunks = extractor.to_rag_chunks(tables)
        print(f"\n🔗 {len(chunks)} chunks ready for the vector store")
    else:
        print("No tables were found.")
