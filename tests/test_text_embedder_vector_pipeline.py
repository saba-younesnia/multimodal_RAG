import sys
from pathlib import Path
import unittest
import json
import numpy as np
from unittest.mock import patch, MagicMock

# ۱. ابتدا مسیر پروژه را تنظیم می‌کنیم (قبل از هر ایمپورت دیگری)
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

# ۲. حالا که مسیر اضافه شد، ایمپورت را انجام می‌دهیم
from src.indexing.text_embedder_and_vector_pipeline import build_index

class TestBuildIndex(unittest.TestCase):
    """
    کلاس تست برای بررسی عملکرد اسکریپت build_index.py
    """

    def setUp(self):
        """
        آماده‌سازی شرایط قبل از هر تست.
        یک فایل جیسون موقت (Mock) می‌سازیم تا اسکریپت بتواند آن را بخواند.
        """
        # داده‌های ساختگی برای تست
        self.mock_chunks = [
            {"id": 1, "text": "User data privacy is important.", "page": 1, "language": "en", "source": "doc1.pdf"},
            {"id": 2, "text": "Users have the right to delete their data.", "page": 2, "language": "en", "source": "doc1.pdf"},
            {"id": 3, "text": "Company policy regarding data retention.", "page": 3, "language": "en", "source": "doc2.pdf"}
        ]
        
        # ساخت مسیر فایل موقت
        self.test_file_path = Path("data/processed/test_chunks1.json")
        self.test_file_path.parent.mkdir(parents=True, exist_ok=True)
        
        # نوشتن داده‌ها در فایل
        with open(self.test_file_path, "w", encoding="utf-8") as f:
            json.dump(self.mock_chunks, f)

    @patch('build_index.Embedder')
    def test_build_index_flow(self, MockEmbedder):
        """
        تست جریان کامل اسکریپت (لود، امبدینگ، ذخیره، جستجو).
        ما کلاس Embedder را شبیه‌سازی می‌کنیم تا نیاز به دانلود مدل نباشد.
        """
        # --- تنظیم رفتار کلاس شبیه‌سازی شده (Mock) ---
        mock_instance = MockEmbedder.return_value
        
        # شبیه‌سازی خروجی متد embed_texts
        # ما ۳ متن داریم، پس باید ۳ بردار با ابعاد ۳۸۴ برگردانیم
        # از اعداد تصادفی استفاده می‌کنیم اما برای تست جستجو، بردار دوم را شبیه به پرسش می‌کنیم
        fake_embeddings = np.random.rand(3, 384).astype(np.float32)
        
        # نرمال‌سازی بردارها (چون Embedder واقعی این کار را می‌کند)
        fake_embeddings = fake_embeddings / np.linalg.norm(fake_embeddings, axis=1, keepdims=True)
        
        mock_instance.embed_texts.return_value = fake_embeddings

        # --- اجرای تابع اصلی ---
        # ما خروجی را پرینت نمی‌کنیم تا ترمینال شلوغ نشود، اما کد اجرا می‌شود
        print("\nRunning build_index main function with mocked Embedder...")
        build_index.main()

        # --- بررسی اینکه آیا متدها صدا زده شدند؟ ---
        
        # ۱. آیا Embedder ساخته شد؟
        MockEmbedder.assert_called_once()
        
        # ۲. آیا embed_texts برای متن‌ها صدا زده شد؟
        # باید یک بار برای متن‌های اصلی و یک بار برای پرسش صدا زده شود (مجموع ۲ بار)
        self.assertEqual(mock_instance.embed_texts.call_count, 2)
        
        # ۳. بررسی ورودی‌های embed_texts
        # اولین بار باید با لیستی به طول ۳ (تعداد چانک‌ها) صدا زده شده باشد
        first_call_args = mock_instance.embed_texts.call_args_list[0][0][0]
        self.assertEqual(len(first_call_args), 3, "تعداد متن‌های ورودی به امبدینگ اشتباه است.")
        
        # دومین بار باید با لیستی به طول ۱ (پرسش) صدا زده شده باشد
        second_call_args = mock_instance.embed_texts.call_args_list[1][0][0]
        self.assertEqual(len(second_call_args), 1, "تعداد پرسش‌های ورودی به امبدینگ اشتباه است.")

        print("Test Passed: The flow works correctly without errors.")

    def tearDown(self):
        """
        تمیز کردن فایل‌های موقت بعد از تست.
        """
        if self.test_file_path.exists():
            self.test_file_path.unlink()

if __name__ == '__main__':
    unittest.main(verbosity=2)