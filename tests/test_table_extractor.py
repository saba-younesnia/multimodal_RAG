# tests/test_table_extractor.py

"""
تست‌های جامع برای TableExtractor
  - Unit tests: تمام متدها با داده مصنوعی
  - Integration test: اجرا روی یک PDF واقعی (auto-generated)
"""

import json
import shutil
import tempfile
import sys
from pathlib import Path

import pandas as pd
import pytest

project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

from src.ingestion.table_extractor import TableExtractor


# ─────────────────────────────────────────────────────────────
# Fixtures
# ─────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def extractor():
    return TableExtractor()


@pytest.fixture
def sample_df():
    """یک DataFrame نمونه برای تست‌های تبدیل."""
    return pd.DataFrame({
        "نام":   ["علی", "سارا", "رضا"],
        "سن":    ["25",  "30",   "22"],
        "شهر":   ["تهران", "مشهد", "اصفهان"],
    })


@pytest.fixture
def raw_table_valid():
    """خروجی خام pdfplumber — سطر اول header."""
    return [
        ["نام",  "سن", "شهر"],
        ["علی",  "25", "تهران"],
        ["سارا", "30", "مشهد"],
        ["رضا",  "22", "اصفهان"],
    ]


@pytest.fixture
def raw_table_with_nulls():
    """جدول خام با سلول‌های None و سطر کاملاً خالی."""
    return [
        ["کالا",   "قیمت", "موجودی"],
        ["لپ‌تاپ", "25000", None],
        [None,     None,    None],      # سطر کاملاً خالی
        ["موبایل", "8000",  "50"],
    ]


@pytest.fixture
def real_pdf_path(tmp_path):
    """
    ساخت یک PDF واقعی با جدول برای integration test.
    از reportlab استفاده می‌کند؛ اگر نصب نباشد تست skip می‌شود.
    """
    pytest.importorskip("reportlab", reason="reportlab نصب نیست — تست PDF رد شد")
    from reportlab.lib.pagesizes import A4
    from reportlab.platypus import SimpleDocTemplate, Table, TableStyle, Paragraph
    from reportlab.lib import colors
    from reportlab.lib.styles import getSampleStyleSheet

    pdf_path = tmp_path / "test_document.pdf"
    doc = SimpleDocTemplate(str(pdf_path), pagesize=A4)
    styles = getSampleStyleSheet()

    # جدول ۱: اطلاعات کارمندان
    data1 = [
        ["نام",       "بخش",       "حقوق",   "سال استخدام"],
        ["احمد رضایی", "مهندسی",   "12000000", "1398"],
        ["مریم کریمی", "بازاریابی", "9500000",  "1400"],
        ["حسین نوری",  "مالی",      "11000000", "1397"],
        ["زهرا احمدی", "مهندسی",   "13500000", "1399"],
    ]

    # جدول ۲: آمار فروش
    data2 = [
        ["ماه",    "فروش (میلیون)", "هدف",   "درصد تحقق"],
        ["فروردین", "450",          "500",   "90%"],
        ["اردیبهشت","520",          "500",   "104%"],
        ["خرداد",   "480",          "550",   "87%"],
    ]

    table1 = Table(data1, colWidths=[120, 100, 100, 100])
    table1.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.grey),
        ("TEXTCOLOR",  (0, 0), (-1, 0), colors.whitesmoke),
        ("GRID",       (0, 0), (-1, -1), 0.5, colors.black),("FONTSIZE",   (0, 0), (-1, -1), 9),
    ]))

    table2 = Table(data2, colWidths=[100, 120, 80, 100])
    table2.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.darkblue),
        ("TEXTCOLOR",  (0, 0), (-1, 0), colors.white),
        ("GRID",       (0, 0), (-1, -1), 0.5, colors.black),
        ("FONTSIZE",   (0, 0), (-1, -1), 9),
    ]))

    content = [
        Paragraph("گزارش منابع انسانی", styles["Title"]),
        Paragraph("جدول ۱: اطلاعات کارمندان", styles["Heading2"]),
        table1,
        Paragraph(" ", styles["Normal"]),
        Paragraph("جدول ۲: آمار فروش فصل اول", styles["Heading2"]),
        table2,
    ]
    doc.build(content)
    return pdf_path


# ─────────────────────────────────────────────────────────────
# Unit Tests — _raw_to_dataframe
# ─────────────────────────────────────────────────────────────

class TestRawToDataframe:

    def test_valid_table_returns_dataframe(self, extractor, raw_table_valid):
        df = extractor._raw_to_dataframe(raw_table_valid)
        assert isinstance(df, pd.DataFrame)
        assert df.shape == (3, 3)
        assert list(df.columns) == ["نام", "سن", "شهر"]

    def test_none_cells_replaced_with_empty_string(self, extractor, raw_table_with_nulls):
        df = extractor._raw_to_dataframe(raw_table_with_nulls)
        assert df is not None
        # سطر کاملاً خالی باید حذف شود
        assert len(df) == 2

    def test_empty_table_returns_none(self, extractor):
        assert extractor._raw_to_dataframe([]) is None
        assert extractor._raw_to_dataframe([["col1"]]) is None  # فقط header

    def test_all_null_rows_dropped(self, extractor):
        raw = [
            ["A", "B"],
            [None, None],
            [None, None],
        ]
        df = extractor._raw_to_dataframe(raw)
        assert df is None or df.empty

    def test_duplicate_column_names_fixed(self, extractor):
        raw = [
            ["نام", "نام", "سن"],
            ["علی", "رضا", "25"],
        ]
        df = extractor._raw_to_dataframe(raw)
        assert df is not None
        assert len(set(df.columns)) == len(df.columns), "نام ستون‌ها باید منحصربه‌فرد باشند"

    def test_empty_column_names_filled(self, extractor):
        raw = [
            ["",    "سن"],
            ["علی", "25"],
        ]
        df = extractor._raw_to_dataframe(raw)
        assert df is not None
        assert "" not in df.columns


# ─────────────────────────────────────────────────────────────
# Unit Tests — _fix_column_names
# ─────────────────────────────────────────────────────────────

class TestFixColumnNames:

    def test_empty_names_replaced(self, extractor):
        result = extractor._fix_column_names(["", "نام", ""])
        assert result[0] == "col_0"
        assert result[2] == "col_2"

    def test_duplicates_get_suffix(self, extractor):
        result = extractor._fix_column_names(["A", "A", "B"])
        assert result[0] == "A"
        assert result[1] == "A_1"
        assert result[2] == "B"

    def test_no_change_for_unique_names(self, extractor):
        cols = ["نام", "سن", "شهر"]
        assert extractor._fix_column_names(cols) == cols


# ─────────────────────────────────────────────────────────────
# Unit Tests — table_to_markdown
# ─────────────────────────────────────────────────────────────

class TestTableToMarkdown:

    def test_output_contains_header(self, extractor, sample_df):
        md = extractor.table_to_markdown(sample_df)
        assert "نام" in md
        assert "سن" in md
        assert "شهر" in md

    def test_output_contains_separator_row(self, extractor, sample_df):
        md = extractor.table_to_markdown(sample_df)
        lines = md.strip().split("\n")
        # خط دوم باید separator باشد (فقط - و |)
        assert all(c in "-| " for c in lines[1])

    def test_output_contains_data_rows(self, extractor, sample_df):
        md = extractor.table_to_markdown(sample_df)
        assert "علی" in md
        assert "تهران" in md

    def test_empty_df_returns_empty_string(self, extractor):
        assert extractor.table_to_markdown(pd.DataFrame()) == ""

    def test_row_count_matches(self, extractor, sample_df):
        md = extractor.table_to_markdown(sample_df)
        lines = [l for l in md.strip().split("\n") if l.strip()]
        # header + separator + 3 data rows = 5
        assert len(lines) == 5

    def test_pipe_delimited_format(self, extractor, sample_df):
        md = extractor.table_to_markdown(sample_df)
        for line in md.strip().split("\n"):
            assert line.startswith("|") and line.endswith("|")


# ─────────────────────────────────────────────────────────────
# Unit Tests — generate_table_summary
# ─────────────────────────────────────────────────────────────

class TestGenerateTableSummary:

    def test_summary_contains_row_count(self, extractor, sample_df):
        summary = extractor.generate_table_summary(sample_df)
        assert "3" in summary  # 3 ردیف

    def test_summary_contains_col_count(self, extractor, sample_df):
        summary = extractor.generate_table_summary(sample_df)
        assert "3" in summary  # 3 ستون

    def test_summary_contains_column_names(self, extractor, sample_df):
        summary = extractor.generate_table_summary(sample_df)
        assert "نام" in summary
        assert "سن" in summary

    def test_summary_contains_sample_values(self, extractor, sample_df):
        summary = extractor.generate_table_summary(sample_df)
        assert "علی" in summary or "سارا" in summary or "رضا" in summary

    def test_summary_includes_page_number(self, extractor, sample_df):
        summary = extractor.generate_table_summary(sample_df, page_num=5)
        assert "5" in summary

    def test_empty_df_returns_message(self, extractor):
        summary = extractor.generate_table_summary(pd.DataFrame())
        assert "خالی" in summary


# ─────────────────────────────────────────────────────────────
# Unit Tests — to_rag_chunks
# ─────────────────────────────────────────────────────────────

class TestToRagChunks:

    def _make_tables(self, extractor, raw_table, doc_id="test"):
        df = extractor._raw_to_dataframe(raw_table)
        return [extractor._process_single_table(raw_table, 1, 1, doc_id)]

    def test_chunk_count_matches_table_count(self, extractor, raw_table_valid):
        tables = self._make_tables(extractor, raw_table_valid)
        chunks = extractor.to_rag_chunks(tables)
        assert len(chunks) == 1

    def test_chunk_has_required_keys(self, extractor, raw_table_valid):
        tables = self._make_tables(extractor, raw_table_valid)
        chunk = extractor.to_rag_chunks(tables)[0]
        assert "text" in chunk
        assert "metadata" in chunk

    def test_chunk_text_contains_markdown_and_summary(self, extractor, raw_table_valid):
        tables = self._make_tables(extractor, raw_table_valid)
        chunk = extractor.to_rag_chunks(tables)[0]
        assert "|" in chunk["text"]          # markdown
        assert "خلاصه" in chunk["text"]      # summary

    def test_chunk_metadata_has_type_table(self, extractor, raw_table_valid):
        tables = self._make_tables(extractor, raw_table_valid)
        chunk = extractor.to_rag_chunks(tables)[0]
        assert chunk["metadata"]["type"] == "table"

    def test_chunk_metadata_has_page(self, extractor, raw_table_valid):
        tables = self._make_tables(extractor, raw_table_valid)
        chunk = extractor.to_rag_chunks(tables)[0]
        assert "page" in chunk["metadata"]


# ─────────────────────────────────────────────────────────────
# Unit Tests — save_tables
# ─────────────────────────────────────────────────────────────

class TestSaveTables:

    def _make_tables(self, extractor, raw_table):
        df = extractor._raw_to_dataframe(raw_table)
        return [extractor._process_single_table(raw_table, 1, 1, "doc")]

    def test_creates_three_format_directories(self, extractor, raw_table_valid, tmp_path):
        tables = self._make_tables(extractor, raw_table_valid)
        extractor.save_tables(tables, output_dir=str(tmp_path))
        assert (tmp_path / "csv").exists()
        assert (tmp_path / "markdown").exists()
        assert (tmp_path / "json").exists()

    def test_csv_file_created_and_readable(self, extractor, raw_table_valid, tmp_path):
        tables = self._make_tables(extractor, raw_table_valid)
        extractor.save_tables(tables, output_dir=str(tmp_path))
        csv_files = list((tmp_path / "csv").glob("*.csv"))
        assert len(csv_files) == 1
        df = pd.read_csv(csv_files[0], encoding="utf-8-sig")
        assert not df.empty

    def test_markdown_file_created(self, extractor, raw_table_valid, tmp_path):
        tables = self._make_tables(extractor, raw_table_valid)
        extractor.save_tables(tables, output_dir=str(tmp_path))
        md_files = list((tmp_path / "markdown").glob("*.md"))
        assert len(md_files) == 1
        content = md_files[0].read_text(encoding="utf-8")
        assert "|" in content

    def test_json_file_valid_and_has_required_keys(self, extractor, raw_table_valid, tmp_path):
        tables = self._make_tables(extractor, raw_table_valid)
        extractor.save_tables(tables, output_dir=str(tmp_path))
        json_files = list((tmp_path / "json").glob("*.json"))
        assert len(json_files) == 1
        data = json.loads(json_files[0].read_text(encoding="utf-8"))
        for key in ("table_id", "page", "markdown", "summary", "metadata"):
            assert key in data

    def test_json_does_not_contain_dataframe(self, extractor, raw_table_valid, tmp_path):
        """DataFrame نباید در JSON ذخیره شود (قابل serialize نیست)."""
        tables = self._make_tables(extractor, raw_table_valid)
        extractor.save_tables(tables, output_dir=str(tmp_path))
        json_files = list((tmp_path / "json").glob("*.json"))
        data = json.loads(json_files[0].read_text(encoding="utf-8"))
        assert "dataframe" not in data


# ─────────────────────────────────────────────────────────────
# Integration Test — PDF واقعی
# ─────────────────────────────────────────────────────────────

class TestRealPDFIntegration:
    """
    اجرای کامل pipeline روی یک PDF واقعی.
    نیاز به: pdfplumber + reportlab
    """

    def test_extract_tables_from_real_pdf(self, extractor, real_pdf_path, tmp_path, capsys):
        """استخراج جداول از PDF واقعی و بررسی کامل pipeline."""
        
        real_pdf_path="tests/pic_test.pdf"
        print(f"\n{'='*60}")
        print(f"📄 PDF: {real_pdf_path}")
        print(f"{'='*60}")

        # ── استخراج ──────────────────────────────────────────
        tables = extractor.extract_tables(str(real_pdf_path), doc_id="integration_test")

        captured = capsys.readouterr()
        print(captured.out)

        assert len(tables) >= 1, "باید حداقل یک جدول استخراج شود"
        print(f"\n✅ تعداد جداول استخراج‌شده: {len(tables)}")# ── بررسی ساختار هر جدول ─────────────────────────────
        for i, table in enumerate(tables):
            print(f"\n{'─'*40}")
            print(f"📊 جدول {i+1}: {table['table_id']}")
            print(f"   صفحه: {table['page']}")
            print(f"   ابعاد: {table['metadata']['rows']} × {table['metadata']['cols']}")
            print(f"   ستون‌ها: {table['metadata']['columns']}")
            print(f"\n   Markdown:\n{table['markdown']}")
            print(f"\n   خلاصه: {table['summary']}")# assertions
            assert "table_id" in table
            assert "page" in table
            assert isinstance(table["dataframe"], pd.DataFrame)
            assert not table["dataframe"].empty
            assert isinstance(table["markdown"], str) and "|" in table["markdown"]
            assert isinstance(table["summary"], str) and len(table["summary"]) > 10
            assert table["metadata"]["rows"] > 0
            assert table["metadata"]["cols"] > 0

        # ── ذخیره‌سازی ───────────────────────────────────────
        output_dir = tmp_path / "output"
        extractor.save_tables(tables, output_dir=str(output_dir))

        csv_count  = len(list((output_dir / "csv").glob("*.csv")))
        md_count   = len(list((output_dir / "markdown").glob("*.md")))
        json_count = len(list((output_dir / "json").glob("*.json")))

        print(f"\n💾 فایل‌های ذخیره‌شده:")
        print(f"   CSV:      {csv_count}")
        print(f"   Markdown: {md_count}")
        print(f"   JSON:     {json_count}")

        assert csv_count  == len(tables)
        assert md_count   == len(tables)
        assert json_count == len(tables)

        # ── RAG chunks ───────────────────────────────────────
        chunks = extractor.to_rag_chunks(tables)
        assert len(chunks) == len(tables)

        print(f"\n🔗 RAG Chunks: {len(chunks)}")
        for chunk in chunks:
            assert len(chunk["text"]) > 20
            assert chunk["metadata"]["type"] == "table"
            print(f"   chunk [{chunk['metadata']['table_id']}]: {len(chunk['text'])} کاراکتر")

        print(f"\n{'='*60}")
        print("✅ Integration test با موفقیت پاس شد!")
        print(f"{'='*60}\n")

    def test_empty_pdf_returns_empty_list(self, extractor, tmp_path):
        """PDF بدون جدول باید لیست خالی برگرداند."""
        pytest.importorskip("reportlab")
        from reportlab.lib.pagesizes import A4
        from reportlab.platypus import SimpleDocTemplate, Paragraph
        from reportlab.lib.styles import getSampleStyleSheet

        pdf_path = tmp_path / "no_tables.pdf"
        doc = SimpleDocTemplate(str(pdf_path), pagesize=A4)
        styles = getSampleStyleSheet()
        doc.build([Paragraph("این PDF هیچ جدولی ندارد.", styles["Normal"])])

        tables = extractor.extract_tables(str(pdf_path), doc_id="empty")
        assert tables == []
