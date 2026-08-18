"""
 تست‌های ماژول چانکینگ

"""

import unittest
import sys
from pathlib import Path

project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

"""

ویژگی‌ها:
- تست سناریوهای واقعی و سناریوهای مرزی (Edge cases)
- تست رفتار بازگشتی RecursiveChunker
- تست اینکه چرا delimiters[1:] باید درست کار کند
- تست عدم وجود جداکننده‌ها → fallback character splitting
- تست زبان فارسی، انگلیسی و ترکیبی
- بدون نیاز به کتابخانه جانبی (فقط unittest استاندارد)

برای اجرا:
    python -m unittest tests/test_chunking.py
"""

import unittest

from src.ingestion.chunking import (
    SentenceChunker,
    ParagraphChunker,
    RecursiveChunker,
    detect_language,
    chunk_text,
)


# ---------------------------------------------------------
#   تست تشخیص زبان
# ---------------------------------------------------------

class TestDetectLanguage(unittest.TestCase):

    def test_detect_language_fa(self):
        text = "این یک متن فارسی است."
        self.assertEqual(detect_language(text), "fa")

    def test_detect_language_en(self):
        text = "This is a pure English sentence."
        self.assertEqual(detect_language(text), "en")

    def test_detect_language_mixed(self):
        text = "متن Mixed English"
        # وجود یک حرف فارسی کافی است
        self.assertEqual(detect_language(text), "fa")

    def test_detect_language_numbers_persian(self):
        text = "سال ۱۴۰۲ بهترین سال است."
        self.assertEqual(detect_language(text), "fa")


# ---------------------------------------------------------
#   تست SentenceChunker
# ---------------------------------------------------------

class TestSentenceChunker(unittest.TestCase):

    def test_sentence_basic(self):
        text = "سلام دنیا. این یک تست است! آیا درست کار می‌کند؟ بله."
        chunks = SentenceChunker.split(text)
        self.assertEqual(len(chunks), 4)
        self.assertTrue(chunks[0].startswith("سلام"))
        self.assertTrue(chunks[-1].startswith("بله"))

    def test_sentence_no_punctuation(self):
        text = "این متن هیچ نقطه و علامتی ندارد"
        chunks = SentenceChunker.split(text)
        # انتظار داریم کل متن یک چانک شود
        self.assertEqual(chunks, [text])

    def test_sentence_short_and_empty_sentences_removed(self):
        text = "سلام. . تست."
        chunks = SentenceChunker.split(text)
        # جمله دوم "." باید حذف شود
        self.assertEqual(len(chunks), 2)


# ---------------------------------------------------------
#   تست ParagraphChunker
# ---------------------------------------------------------

class TestParagraphChunker(unittest.TestCase):

    def test_paragraph_basic(self):
        text = "پاراگراف اول.\n\nپاراگراف دوم.\n\nپاراگراف سوم."
        chunks = ParagraphChunker.split(text)
        self.assertEqual(len(chunks), 3)
        self.assertIn("اول", chunks[0])
        self.assertIn("دوم", chunks[1])

    def test_paragraph_single(self):
        text = "فقط یک پاراگراف"
        chunks = ParagraphChunker.split(text)
        self.assertEqual(chunks, [text])

    def test_paragraph_strip_whitespaces(self):
        text = "  پاراگراف اول  \n\n   پاراگراف دوم "
        chunks = ParagraphChunker.split(text)
        self.assertEqual(chunks[0], "پاراگراف اول")
        self.assertEqual(chunks[1], "پاراگراف دوم")


# ---------------------------------------------------------
#   تست RecursiveChunker
# ---------------------------------------------------------

class TestRecursiveChunker(unittest.TestCase):

    def test_respects_max_length(self):
        text = "سلام دنیا " * 50
        chunker = RecursiveChunker(max_length=60)
        chunks = chunker.split(text)

        # همه چانک‌ها باید <= 60 باشند
        self.assertTrue(all(len(c) <= 60 for c in chunks))
        self.assertGreater(len(chunks), 1)

    def test_recursive_fallback_character_split(self):
        # متن بدون هیچ دلیمیتر
        text = "A" * 200
        chunker = RecursiveChunker(max_length=50)
        chunks = chunker.split(text)

        # همه بجز آخر باید دقیقا 50 باشند
        for c in chunks[:-1]:
            self.assertEqual(len(c), 50)

    def test_recursive_hierarchy_works(self):
        # دارای پاراگراف → جمله → کلمه
        text = "این یک جمله تست است. جمله دوم.\n\nپاراگراف دوم بسیار طولانی است."
        chunker = RecursiveChunker(max_length=40)
        chunks = chunker.split(text)

        self.assertGreaterEqual(len(chunks), 2)
        self.assertTrue(any("پاراگراف دوم" in c for c in chunks))

    def test_recursive_delimiter_skipping(self):
        """
        این تست یک نکته مهم را بررسی می‌کند:
        وقتی یک دلیمیتر جواب نمی‌دهد، باید به دلیمیتر بعدی در لیست برود.
        یعنی: جداکننده فعلی حذف شود.
        """

        # یک متن بدون پارگراف اما دارای جمله"
        text = "سطر اول\nسطر دوم\nسطر سوم" * 10  # طولانی
        chunker = RecursiveChunker(max_length=30)
        chunks = chunker.split(text)

        # پس باید چند چانک ایجاد شود
        self.assertGreater(len(chunks), 1)


# ---------------------------------------------------------
#   تست chunk_text (تابع سطح بالا)
# ---------------------------------------------------------

class TestChunkText(unittest.TestCase):

    def test_sentence_mode(self):
        text = "جمله اول. جمله دوم."
        chunks = chunk_text(text, method="sentence")
        self.assertEqual(len(chunks), 2)

    def test_paragraph_mode(self):
        text = "یک پاراگراف.\n\nدو پاراگراف."
        chunks = chunk_text(text, method="paragraph")
        self.assertEqual(len(chunks), 2)

    def test_recursive_mode(self):
        text = "سلام دنیا . hi world \n\n lgjflgj \n" * 20
        chunks = chunk_text(text, method="recursive", max_length=35)
        self.assertTrue(all(len(c) <= 35 for c in chunks))

    def test_invalid_method(self):
        with self.assertRaises(ValueError):
            chunk_text("test", method="unknown")


# اجرای مستقیم فایل
if __name__ == "__main__":
    unittest.main()
