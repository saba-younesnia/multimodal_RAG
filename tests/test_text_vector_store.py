import sys
from pathlib import Path
import unittest
import numpy as np

# اضافه کردن مسیر پروژه برای ایمپورت کردن ماژول‌ها
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

from src.vectorization.text_vector_store import VectorStore

class TestVectorStore(unittest.TestCase):
    """
    کلاس تست برای بررسی عملکرد کلاس VectorStore با خروجی‌های چاپ شده.
    """
    
    def setUp(self):
        """
        این متد قبل از هر تست اجرا می‌شود تا شرایط اولیه را فراهم کند.
        """
        print("\n" + "="*50)
        print("Setting up test data...")
        print("="*50)
        
        # ایجاد یک پایگاه داده با ابعاد ۳
        self.store = VectorStore(dim=3)
        
        # ساخت داده‌های ساختگی
        self.vectors_1 = np.array([
            [1.0, 0.0, 0.0], # سند ۱
            [0.0, 1.0, 0.0], # سند ۲
            [0.0, 0.0, 1.0]  # سند ۳
        ])
        
        self.metadatas_1 = [
            {"id": 1, "text": "سیب قرمز است"},
            {"id": 2, "text": "پرتقال نارنجی است"},
            {"id": 3, "text": "موز زرد است"}
        ]
        
        print(f"Input vectors:\n{self.vectors_1}")
        print(f"Input metadatas: {self.metadatas_1}")
        
        # اضافه کردن داده‌ها به پایگاه
        self.store.add(self.vectors_1, self.metadatas_1)
        print("Data successfully added to VectorStore.")

    def test_add_functionality(self):
        """
        تست: آیا متد add بردارها را درست ذخیره می‌کند؟
        """
        print("\n--- Test 1: Check Storage (Add) ---")
        
        stored_count = self.store.vectors.shape[0]
        print(f"Number of vectors stored in memory: {stored_count}")
        print(f"Expected: 3")
        
        metadata_count = len(self.store.metadatas)
        print(f"Number of metadatas stored: {metadata_count}")
        
        # چک کردن
        self.assertEqual(stored_count, 3, "تعداد بردارها اشتباه است.")
        self.assertEqual(metadata_count, 3, "تعداد متادیتاها اشتباه است.")
        print("Storage test passed.")

    def test_search_retrieval(self):
        """
        تست: آیا جستجو بردار مشابه را پیدا می‌کند؟
        """
        print("\n--- Test 2: Check Retrieval (Search Retrieval) ---")
        
        # پرسش دقیقاً مشابه سند اول
        query_vector = np.array([[1.0, 0.0, 0.0]])
        print(f"Query vector: {query_vector}")
        print("This vector should be exactly similar to Document 1 (Apple).")
        
        # جستجو
        results = self.store.search(query_vector, k=1)
        
        print(f"Number of results found: {len(results)}")
        if len(results) > 0:
            print(f"First result: {results[0]}")
        
        # چک کردن
        self.assertEqual(len(results), 1, "تعداد نتایج اشتباه است.")
        self.assertEqual(results[0]["metadata"]["id"], 1, "سند اشتباهی پیدا شد.")
        print("Retrieval test passed.")

    def test_search_ranking(self):
        """
        تست: آیا نتایج بر اساس امتیاز شباهت مرتب شده‌اند؟
        """
        print("\n--- Test 3: Check Ranking ---")
        
        # پرسش کمی به سمت سند ۱ متمایل است
        query_vector = np.array([[0.9, 0.1, 0.0]])
        print(f"Query vector: {query_vector}")
        print("This vector is closer to Document 1 (1.0) than Document 2 (0.0).")
        
        # جستجو برای ۲ نتیجه برتر
        results = self.store.search(query_vector, k=2)
        
        print(f"Requested results count: 2")
        for i, res in enumerate(results):
            print(f"Rank {i+1}: Doc ID={res['metadata']['id']}, Score={res['score']:.4f}")
        
        # استخراج امتیازها برای مقایسه
        score_first = results[0]["score"]
        score_second = results[1]["score"]
        
        print(f"Comparison: First score ({score_first:.4f}) must be greater than Second score ({score_second:.4f}).")
        
        # چک کردن
        self.assertGreater(score_first, score_second, "نتایج مرتب نشده‌اند.")
        print("Ranking test passed.")

    def test_add_multiple_batches(self):
        """
        تست: آیا می‌توانیم داده‌ها را در چند مرحله اضافه کنیم؟
        """
        print("\n--- Test 4: Check Multiple Batches ---")
        
        initial_count = self.store.vectors.shape[0]
        print(f"Current document count: {initial_count}")
        
        # اضافه کردن یک دسته جدید
        new_vectors = np.array([[1.0, 1.0, 0.0]])
        new_metas = [{"id": 4, "text": "new document"}]
        
        print(f"Adding new document: {new_metas[0]}")
        self.store.add(new_vectors, new_metas)
        
        final_count = self.store.vectors.shape[0]
        print(f"Final document count: {final_count}")
        print(f"Expected: {initial_count + 1}")
        
        # چک کردن
        self.assertEqual(final_count, initial_count + 1, "افزودن دسته دوم ناموفق بود.")
        print("Multiple batches test passed.")

if __name__ == '__main__':
    # اجرای تست‌ها
    # verbosity=2 باعث می‌شود جزئیات بیشتری چاپ شود
    unittest.main(verbosity=2)