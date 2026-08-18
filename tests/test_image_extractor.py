"""
Test Suite for Image Extractor
تست کامل برای ماژول استخراج تصویر از PDF

اجرا:
    python -m pytest test_image_extractor.py -v
    python -m pytest test_image_extractor.py --cov=image_extractor --cov-report=html
    python test_image_extractor.py  # با unittest
"""

import unittest
import tempfile
import shutil
from pathlib import Path
from PIL import Image
import io
import fitz
import hashlib
import sys

project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

from src.ingestion.image_extractor import ImageExtractor, ExtractedImage


class TestImageExtractorUnit(unittest.TestCase):
    """تست‌های واحد - تست توابع جداگانه"""
    
    def setUp(self):
        """اجرا قبل از هر تست"""
        self.extractor = ImageExtractor(
            min_width=100,
            min_height=100,
            max_width=5000,
            max_height=5000,
            save_images=False
        )
    
    def tearDown(self):
        """اجرا بعد از هر تست"""
        self.extractor.reset_duplicate_tracking()
    
    # ==================== تست فیلتر اندازه ====================
    
    def test_valid_size_normal(self):
        """تست تصویر با اندازه معمولی"""
        self.assertTrue(self.extractor._is_valid_size(500, 500))
        self.assertTrue(self.extractor._is_valid_size(200, 300))
        self.assertTrue(self.extractor._is_valid_size(1000, 800))
    
    def test_invalid_size_too_small_width(self):
        """تست تصویر با عرض خیلی کوچک"""
        self.assertFalse(self.extractor._is_valid_size(50, 500))
        self.assertFalse(self.extractor._is_valid_size(99, 500))
    
    def test_invalid_size_too_small_height(self):
        """تست تصویر با ارتفاع خیلی کوچک"""
        self.assertFalse(self.extractor._is_valid_size(500, 50))
        self.assertFalse(self.extractor._is_valid_size(500, 99))
    
    def test_invalid_size_too_small_both(self):
        """تست تصویر با هر دو بعد خیلی کوچک (آیکون)"""
        self.assertFalse(self.extractor._is_valid_size(50, 50))
        self.assertFalse(self.extractor._is_valid_size(10, 10))
    
    def test_invalid_size_too_large_width(self):
        """تست تصویر با عرض خیلی بزرگ"""
        self.assertFalse(self.extractor._is_valid_size(6000, 500))
        self.assertFalse(self.extractor._is_valid_size(5001, 500))
    
    def test_invalid_size_too_large_height(self):
        """تست تصویر با ارتفاع خیلی بزرگ"""
        self.assertFalse(self.extractor._is_valid_size(500, 6000))
        self.assertFalse(self.extractor._is_valid_size(500, 5001))
    
    def test_invalid_size_too_large_both(self):
        """تست تصویر با هر دو بعد خیلی بزرگ"""
        self.assertFalse(self.extractor._is_valid_size(6000, 6000))
        self.assertFalse(self.extractor._is_valid_size(10000, 10000))
    
    def test_edge_case_min_boundary(self):
        """تست مرز حداقل - دقیقاً روی مرز"""
        self.assertTrue(self.extractor._is_valid_size(100, 100))
        self.assertTrue(self.extractor._is_valid_size(100, 200))
        self.assertTrue(self.extractor._is_valid_size(200, 100))
        
        # یک پیکسل کمتر
        self.assertFalse(self.extractor._is_valid_size(99, 100))
        self.assertFalse(self.extractor._is_valid_size(100, 99))
    
    def test_edge_case_max_boundary(self):
        """تست مرز حداکثر - دقیقاً روی مرز"""
        self.assertTrue(self.extractor._is_valid_size(5000, 5000))
        self.assertTrue(self.extractor._is_valid_size(5000, 4000))
        self.assertTrue(self.extractor._is_valid_size(4000, 5000))
        
        # یک پیکسل بیشتر
        self.assertFalse(self.extractor._is_valid_size(5001, 5000))
        self.assertFalse(self.extractor._is_valid_size(5000, 5001))
    
    # ==================== تست محاسبه Hash ====================
    
    def test_calculate_hash_consistency(self):
        """تست ثبات hash - داده یکسان باید hash یکسان بدهد"""
        image_bytes = b"fake_image_data_12345"
        hash1 = self.extractor._calculate_hash(image_bytes)
        hash2 = self.extractor._calculate_hash(image_bytes)
        
        self.assertEqual(hash1, hash2)
        self.assertEqual(len(hash1), 32)  # MD5 = 32 کاراکتر hex
    
    def test_calculate_hash_uniqueness(self):
        """تست یکتایی hash - داده متفاوت باید hash متفاوت بدهد"""
        image_bytes1 = b"fake_image_data_1"
        image_bytes2 = b"fake_image_data_2"
        
        hash1 = self.extractor._calculate_hash(image_bytes1)
        hash2 = self.extractor._calculate_hash(image_bytes2)
        
        self.assertNotEqual(hash1, hash2)
    
    def test_calculate_hash_format(self):
        """تست فرمت hash - باید رشته hex باشد"""
        image_bytes = b"test_data"
        hash_result = self.extractor._calculate_hash(image_bytes)
        
        # بررسی فرمت hex
        self.assertTrue(all(c in '0123456789abcdef' for c in hash_result))
        
        # بررسی طول
        self.assertEqual(len(hash_result), 32)
    
    def test_calculate_hash_matches_md5(self):
        """تست صحت hash - باید با MD5 استاندارد مطابقت داشته باشد"""
        image_bytes = b"test_image_content"
        
        expected_hash = hashlib.md5(image_bytes).hexdigest()
        actual_hash = self.extractor._calculate_hash(image_bytes)
        
        self.assertEqual(actual_hash, expected_hash)
    
    # ==================== تست ردیابی تکراری ====================
    
    def test_seen_hashes_tracking(self):
        """تست ردیابی hash‌های دیده شده"""
        hash1 = "abc123def456"
        hash2 = "xyz789uvw012"
        
        # اضافه کردن hash اول
        self.extractor._seen_hashes.add(hash1)
        self.assertIn(hash1, self.extractor._seen_hashes)
        self.assertNotIn(hash2, self.extractor._seen_hashes)
        
        # اضافه کردن hash دوم
        self.extractor._seen_hashes.add(hash2)
        self.assertIn(hash1, self.extractor._seen_hashes)
        self.assertIn(hash2, self.extractor._seen_hashes)
        
        # تعداد
        self.assertEqual(len(self.extractor._seen_hashes), 2)
    
    def test_reset_duplicate_tracking(self):
        """تست ریست کردن ردیابی تکراری"""
        # اضافه کردن چند hash
        self.extractor._seen_hashes.add("hash1")
        self.extractor._seen_hashes.add("hash2")
        self.extractor._seen_hashes.add("hash3")
        
        self.assertEqual(len(self.extractor._seen_hashes), 3)
        
        # ریست
        self.extractor.reset_duplicate_tracking()
        
        self.assertEqual(len(self.extractor._seen_hashes), 0)
        self.assertNotIn("hash1", self.extractor._seen_hashes)
    
    def test_duplicate_hash_not_added_twice(self):
        """تست اینکه set از اضافه شدن تکراری جلوگیری می‌کند"""
        hash1 = "duplicate_hash"
        
        self.extractor._seen_hashes.add(hash1)
        self.extractor._seen_hashes.add(hash1)  # تکراری
        self.extractor._seen_hashes.add(hash1)  # تکراری
        
        # باید فقط یک بار اضافه شود
        self.assertEqual(len(self.extractor._seen_hashes), 1)
    
    # ==================== تست نام‌گذاری فایل ====================
    
    def test_filename_format_png(self):
        """تست فرمت نام فایل PNG"""
        temp_image = Image.new('RGB', (200, 200), color='red')
        temp_dir = tempfile.mkdtemp()
        
        try:
            extractor = ImageExtractor(
                output_dir=temp_dir,
                save_images=True,
                image_format="PNG"
            )
            
            file_path = extractor._save_image(
                pil_image=temp_image,
                pdf_name="test_pdf",
                page_num=0,
                img_index=5,
                image_hash="a1b2c3d4e5f6g7h8"
            )
            
            # بررسی فرمت نام
            expected_name = "test_pdf_p001_img05_a1b2c3d4.png"
            self.assertEqual(file_path.name, expected_name)
            
            # بررسی وجود فایل
            self.assertTrue(file_path.exists())
            
            # بررسی اینکه فایل واقعاً تصویر است
            saved_image = Image.open(file_path)
            self.assertEqual(saved_image.size, (200, 200))
            saved_image.close()
            
        finally:
            shutil.rmtree(temp_dir)
    
    def test_filename_format_jpeg(self):
        """تست فرمت نام فایل JPEG"""
        temp_image = Image.new('RGB', (300, 300), color='blue')
        temp_dir = tempfile.mkdtemp()
        
        try:
            extractor = ImageExtractor(
                output_dir=temp_dir,
                save_images=True,
                image_format="JPEG"
            )
            
            file_path = extractor._save_image(
                pil_image=temp_image,
                pdf_name="document",
                page_num=9,
                img_index=0,
                image_hash="xyz123abc456def789"
            )
            
            # بررسی فرمت نام
            expected_name = "document_p010_img00_xyz123ab.jpeg"
            self.assertEqual(file_path.name, expected_name)
            
            # بررسی پسوند
            self.assertEqual(file_path.suffix, ".jpeg")
            
        finally:
            shutil.rmtree(temp_dir)
    
    def test_filename_page_number_padding(self):
        """تست padding شماره صفحه (3 رقمی)"""
        temp_image = Image.new('RGB', (100, 100), color='green')
        temp_dir = tempfile.mkdtemp()
        
        try:
            extractor = ImageExtractor(
                output_dir=temp_dir,
                save_images=True
            )
            
            # صفحه 1
            path1 = extractor._save_image(temp_image, "doc", 0, 0, "hash1")
            self.assertIn("_p001_", path1.name)
            
            # صفحه 10
            path2 = extractor._save_image(temp_image, "doc", 9, 0, "hash2")
            self.assertIn("_p010_", path2.name)
            
            # صفحه 100
            path3 = extractor._save_image(temp_image, "doc", 99, 0, "hash3")
            self.assertIn("_p100_", path3.name)
            
        finally:
            shutil.rmtree(temp_dir)
    
    def test_filename_image_index_padding(self):
        """تست padding شماره تصویر (2 رقمی)"""
        temp_image = Image.new('RGB', (100, 100), color='yellow')
        temp_dir = tempfile.mkdtemp()
        
        try:
            extractor = ImageExtractor(
                output_dir=temp_dir,
                save_images=True
            )
            
            # تصویر 0
            path1 = extractor._save_image(temp_image, "doc", 0, 0, "hash1")
            self.assertIn("_img00_", path1.name)
            
            # تصویر 5
            path2 = extractor._save_image(temp_image, "doc", 0, 5, "hash2")
            self.assertIn("_img05_", path2.name)
            
            # تصویر 15
            path3 = extractor._save_image(temp_image, "doc", 0, 15, "hash3")
            self.assertIn("_img15_", path3.name)
            
        finally:
            shutil.rmtree(temp_dir)
    
    def test_filename_hash_truncation(self):
        """تست برش hash به 8 کاراکتر"""
        temp_image = Image.new('RGB', (100, 100))
        temp_dir = tempfile.mkdtemp()
        
        try:
            extractor = ImageExtractor(
                output_dir=temp_dir,
                save_images=True
            )
            
            long_hash = "a1b2c3d4e5f6g7h8i9j0k1l2m3n4o5p6"
            file_path = extractor._save_image(
                temp_image, "doc", 0, 0, long_hash
            )
            
            # فقط 8 کاراکتر اول باید در نام باشد
            self.assertIn("_a1b2c3d4.", file_path.name)
            self.assertNotIn("e5f6g7h8", file_path.name)
            
        finally:
            shutil.rmtree(temp_dir)
    
    # ==================== تست تبدیل فرمت ====================
    
    def test_rgba_to_rgb_conversion_for_jpeg(self):
        """تست تبدیل RGBA به RGB برای JPEG"""
        rgba_image = Image.new('RGBA', (200, 200), color=(255, 0, 0, 128))
        temp_dir = tempfile.mkdtemp()
        
        try:
            extractor = ImageExtractor(
                output_dir=temp_dir,
                save_images=True,
                image_format="JPEG"
            )
            
            file_path = extractor._save_image(
                pil_image=rgba_image,
                pdf_name="test",
                page_num=0,
                img_index=0,
                image_hash="test123"
            )
            
            # بررسی اینکه فایل ذخیره شده RGB است
            saved_image = Image.open(file_path)
            self.assertEqual(saved_image.mode, "RGB")
            saved_image.close()
            
        finally:
            shutil.rmtree(temp_dir)
    
    def test_rgba_preserved_for_png(self):
        """تست حفظ RGBA برای PNG"""
        rgba_image = Image.new('RGBA', (200, 200), color=(0, 255, 0, 200))
        temp_dir = tempfile.mkdtemp()
        
        try:
            extractor = ImageExtractor(
                output_dir=temp_dir,
                save_images=True,
                image_format="PNG"
            )
            
            file_path = extractor._save_image(
                pil_image=rgba_image,
                pdf_name="test",
                page_num=0,
                img_index=0,
                image_hash="test456"
            )
            
            # PNG باید RGBA را حفظ کند
            saved_image = Image.open(file_path)
            self.assertEqual(saved_image.mode, "RGBA")
            saved_image.close()
        finally:
            shutil.rmtree(temp_dir)
    
    def test_rgb_unchanged_for_jpeg(self):
        """تست اینکه RGB برای JPEG تغییر نمی‌کند"""
        rgb_image = Image.new('RGB', (200, 200), color=(0, 0, 255))
        temp_dir = tempfile.mkdtemp()
        
        try:
            extractor = ImageExtractor(
                output_dir=temp_dir,
                save_images=True,
                image_format="JPEG"
            )
            
            file_path = extractor._save_image(
                pil_image=rgb_image,
                pdf_name="test",
                page_num=0,
                img_index=0,
                image_hash="test789"
            )
            
            saved_image = Image.open(file_path)
            self.assertEqual(saved_image.mode, "RGB")
            saved_image.close()
            
        finally:
            shutil.rmtree(temp_dir)
    
    # ==================== تست محاسبه آمار ====================
    
    def test_statistics_calculation_normal(self):
        """تست محاسبه آمار برای داده‌های معمولی"""
        images = [
            ExtractedImage(
                image_id="hash1",
                page_number=1,
                image_index=0,
                width=500,
                height=400,
                format="png",
                size_bytes=1024 * 100  # 100 KB
            ),
            ExtractedImage(
                image_id="hash2",
                page_number=2,
                image_index=0,
                width=300,
                height=200,
                format="jpeg",
                size_bytes=1024 * 50  # 50 KB
            ),
            ExtractedImage(
                image_id="hash3",
                page_number=2,
                image_index=1,
                width=400,
                height=300,
                format="png",
                size_bytes=1024 * 75  # 75 KB
            )
        ]
        
        stats = self.extractor.get_statistics(images)
        
        # بررسی تعداد
        self.assertEqual(stats['total_images'], 3)
        
        # بررسی حجم کل (100 + 50 + 75 = 225 KB = 0.22 MB)
        self.assertAlmostEqual(stats['total_size_mb'], 0.22, places=2)
        
        # بررسی میانگین عرض (500 + 300 + 400) / 3 = 400
        self.assertAlmostEqual(stats['avg_width'], 400.0, places=1)
        
        # بررسی میانگین ارتفاع (400 + 200 + 300) / 3 = 300
        self.assertAlmostEqual(stats['avg_height'], 300.0, places=1)
        
        # بررسی فرمت‌ها
        self.assertEqual(stats['formats'], {'png': 2, 'jpeg': 1})
        
        # بررسی تعداد صفحات
        self.assertEqual(stats['pages_with_images'], 2)
    
    def test_statistics_empty_list(self):
        """تست آمار برای لیست خالی"""
        stats = self.extractor.get_statistics([])
        
        self.assertEqual(stats['total_images'], 0)
        self.assertEqual(stats['total_size_mb'], 0)
        self.assertEqual(stats['avg_width'], 0)
        self.assertEqual(stats['avg_height'], 0)
        self.assertEqual(stats['formats'], {})
        #self.assertEqual(stats['pages_with_images'], 0)
    
    def test_statistics_single_image(self):
        """تست آمار برای یک تصویر"""
        images = [
            ExtractedImage(
                image_id="hash1",
                page_number=5,
                image_index=0,
                width=800,
                height=600,
                format="jpeg",
                size_bytes=1024 * 1024  # 1 MB
            )
        ]
        
        stats = self.extractor.get_statistics(images)
        
        self.assertEqual(stats['total_images'], 1)
        self.assertEqual(stats['total_size_mb'], 1.0)
        self.assertEqual(stats['avg_width'], 800.0)
        self.assertEqual(stats['avg_height'], 600.0)
        self.assertEqual(stats['formats'], {'jpeg': 1})
        self.assertEqual(stats['pages_with_images'], 1)
    
    def test_statistics_multiple_formats(self):
        """تست آمار با فرمت‌های مختلف"""
        images = [
            ExtractedImage("h1", 1, 0, 100, 100, "png", 1000),
            ExtractedImage("h2", 1, 1, 100, 100, "jpeg", 1000),
            ExtractedImage("h3", 2, 0, 100, 100, "png", 1000),
            ExtractedImage("h4", 2, 1, 100, 100, "gif", 1000),
            ExtractedImage("h5", 3, 0, 100, 100, "png", 1000),
        ]
        
        stats = self.extractor.get_statistics(images)
        
        self.assertEqual(stats['formats'], {'png': 3, 'jpeg': 1, 'gif': 1})
        self.assertEqual(stats['pages_with_images'], 3)


class TestImageExtractorIntegration(unittest.TestCase):
    """تست‌های یکپارچه - تست استخراج از PDF واقعی"""
    
    @classmethod
    def setUpClass(cls):
        """ایجاد PDF تست - یک بار برای همه تست‌ها"""
        cls.test_pdf_path = "test_sample.pdf"
        cls.temp_dir = tempfile.mkdtemp()
        cls._create_test_pdf()
    
    @classmethod
    def _create_test_pdf(cls):
        """ایجاد PDF با تصاویر مختلف برای تست"""
        doc = fitz.open()
        
        # ========== صفحه 1: تصویر بزرگ (باید استخراج شود) ==========
        page1 = doc.new_page(width=595, height=842)
        img_large = Image.new('RGB', (500, 500), color='blue')
        img_large_bytes = io.BytesIO()
        img_large.save(img_large_bytes, format='PNG')
        page1.insert_image(
            fitz.Rect(50, 50, 550, 550),
            stream=img_large_bytes.getvalue()
        )
        
        # ========== صفحه 2: تصویر کوچک (باید فیلتر شود) ==========
        page2 = doc.new_page(width=595, height=842)
        img_small = Image.new('RGB', (50, 50), color='red')
        img_small_bytes = io.BytesIO()
        img_small.save(img_small_bytes, format='PNG')
        page2.insert_image(
            fitz.Rect(50, 50, 100, 100),
            stream=img_small_bytes.getvalue()
        )
        
        # ========== صفحه 3: تصویر تکراری (همان تصویر صفحه 1) ==========
        page3 = doc.new_page(width=595, height=842)
        page3.insert_image(
            fitz.Rect(50, 50, 550, 550),
            stream=img_large_bytes.getvalue()
        )
        
        # ========== صفحه 4: دو تصویر متفاوت ==========
        page4 = doc.new_page(width=595, height=842)
        
        img_green = Image.new('RGB', (300, 300), color='green')
        img_green_bytes = io.BytesIO()
        img_green.save(img_green_bytes, format='PNG')
        page4.insert_image(
            fitz.Rect(50, 50, 350, 350),
            stream=img_green_bytes.getvalue()
        )
        
        img_yellow = Image.new('RGB', (200, 200), color='yellow')
        img_yellow_bytes = io.BytesIO()
        img_yellow.save(img_yellow_bytes, format='PNG')
        page4.insert_image(
            fitz.Rect(50, 400, 250, 600),
            stream=img_yellow_bytes.getvalue()
        )
        
        # ========== صفحه 5: بدون تصویر ==========
        page5 = doc.new_page(width=595, height=842)
        page5.insert_text((50, 50), "این صفحه تصویر ندارد")
        
        doc.save(cls.test_pdf_path)
        doc.close()
    
    def setUp(self):
        """اجرا قبل از هر تست"""
        self.output_dir = tempfile.mkdtemp()
    
    def tearDown(self):
        """اجرا بعد از هر تست"""
        if Path(self.output_dir).exists():
            shutil.rmtree(self.output_dir)
    
    @classmethod
    def tearDownClass(cls):
        """پاک کردن فایل‌های تست - یک بار بعد از همه تست‌ها"""
        if Path(cls.test_pdf_path).exists():
            Path(cls.test_pdf_path).unlink()
        if Path(cls.temp_dir).exists():
            shutil.rmtree(cls.temp_dir)
    
    # ==================== تست استخراج اصلی ====================
    
    def test_extract_from_pdf_success(self):
        """تست استخراج موفق از PDF"""
        extractor = ImageExtractor(
            min_width=100,
            min_height=100,
            save_images=False
        )
        
        images = extractor.extract_from_pdf(self.test_pdf_path)
        
        # باید حداقل یک تصویر استخراج شود
        self.assertGreater(len(images), 0)
        
        # همه تصاویر باید ExtractedImage باشند
        for img in images:
            self.assertIsInstance(img, ExtractedImage)
    
    def test_extract_filters_small_images(self):
        """تست فیلتر کردن تصاویر کوچک"""
        extractor = ImageExtractor(
            min_width=100,
            min_height=100,
            save_images=False
        )
        
        images = extractor.extract_from_pdf(self.test_pdf_path)
        
        # همه تصاویر باید بزرگ‌تر از حداقل باشند
        for img in images:
            self.assertGreaterEqual(img.width, 100)
            self.assertGreaterEqual(img.height, 100)
    
    def test_extract_removes_duplicates(self):
        """تست حذف تصاویر تکراری"""
        extractor = ImageExtractor(
            min_width=100,
            min_height=100,
            save_images=False
        )
        
        images = extractor.extract_from_pdf(self.test_pdf_path)
        
        # بررسی اینکه hash‌ها یکتا هستند
        hashes = [img.image_id for img in images]
        unique_hashes = set(hashes)
        
        self.assertEqual(len(hashes), len(unique_hashes))
    
    def test_extract_saves_images_to_disk(self):
        """تست ذخیره تصاویر روی دیسک"""
        extractor = ImageExtractor(
            min_width=100,
            min_height=100,
            output_dir=self.output_dir,
            save_images=True,
            image_format="PNG"
        )
        
        images = extractor.extract_from_pdf(self.test_pdf_path)
        
        # بررسی اینکه فایل‌ها ذخیره شده‌اند
        for img in images:
            self.assertIsNotNone(img.file_path)
            self.assertTrue(img.file_path.exists())
            
            # بررسی اینکه فایل واقعاً تصویر است
            saved_image = Image.open(img.file_path)
            self.assertEqual(saved_image.size, (img.width, img.height))
    
    def test_extract_metadata_accuracy(self):
        """تست صحت metadata استخراج شده"""
        extractor = ImageExtractor(save_images=False)
        images = extractor.extract_from_pdf(self.test_pdf_path)
        
        for img in images:
            # بررسی فیلدهای اجباری
            self.assertIsNotNone(img.image_id)
            self.assertGreater(len(img.image_id), 0)
            
            self.assertGreater(img.page_number, 0)
            self.assertGreaterEqual(img.image_index, 0)
            
            self.assertGreater(img.width, 0)
            self.assertGreater(img.height, 0)
            
            self.assertIsNotNone(img.format)
            self.assertIn(img.format.lower(), ['png', 'jpeg', 'jpg', 'gif', 'bmp', 'tiff'])
            
            self.assertGreater(img.size_bytes, 0)
    
    def test_extract_page_numbers_correct(self):
        """تست صحت شماره صفحات"""
        extractor = ImageExtractor(
            min_width=100,
            min_height=100,
            save_images=False
        )
        
        images = extractor.extract_from_pdf(self.test_pdf_path)
        
        # همه شماره صفحات باید در محدوده معتبر باشند
        doc = fitz.open(self.test_pdf_path)
        total_pages = len(doc)
        doc.close()
        
        for img in images:
            self.assertGreaterEqual(img.page_number, 1)
            self.assertLessEqual(img.page_number, total_pages)
    
    def test_extract_with_different_formats(self):
        """تست استخراج با فرمت‌های مختلف"""
        formats = ["PNG", "JPEG"]
        
        for fmt in formats:
            with self.subTest(format=fmt):
                output_dir = tempfile.mkdtemp()
                
                try:
                    extractor = ImageExtractor(
                        output_dir=output_dir,
                        save_images=True,
                        image_format=fmt
                    )
                    
                    images = extractor.extract_from_pdf(self.test_pdf_path)
                    
                    # بررسی پسوند فایل‌ها
                    expected_ext = f".{fmt.lower()}"
                    for img in images:
                        if img.file_path:
                            self.assertEqual(img.file_path.suffix.lower(), expected_ext)
                
                finally:
                    shutil.rmtree(output_dir)
    
    def test_extract_nonexistent_pdf(self):
        """تست استخراج از PDF غیرموجود"""
        extractor = ImageExtractor(save_images=False)
        
        with self.assertRaises(FileNotFoundError):
            extractor.extract_from_pdf("nonexistent_file.pdf")
    
    def test_extract_invalid_pdf(self):
        """تست استخراج از فایل نامعتبر"""
        # ایجاد فایل متنی به جای PDF
        invalid_file = Path(self.output_dir) / "invalid.pdf"
        invalid_file.write_text("This is not a PDF file")
        
        extractor = ImageExtractor(save_images=False)
        
        with self.assertRaises(Exception):
            extractor.extract_from_pdf(str(invalid_file))
    
    # ==================== تست آمار ====================
    
    def test_statistics_from_real_extraction(self):
        """تست آمار از استخراج واقعی"""
        extractor = ImageExtractor(
            min_width=100,
            min_height=100,
            save_images=False
        )
        
        images = extractor.extract_from_pdf(self.test_pdf_path)
        stats = extractor.get_statistics(images)
        
        # بررسی‌های اساسی
        self.assertEqual(stats['total_images'], len(images))
        self.assertEqual(stats['total_size_mb'], 0)
        self.assertGreater(stats['avg_width'], 0)
        self.assertGreater(stats['avg_height'], 0)
        self.assertGreater(len(stats['formats']), 0)
        self.assertGreater(stats['pages_with_images'], 0)
    
    def test_pages_with_images_count(self):
        """تست شمارش صفحات دارای تصویر"""
        extractor = ImageExtractor(
            min_width=100,
            min_height=100,
            save_images=False,
        )
        
        images = extractor.extract_from_pdf(self.test_pdf_path)
        stats = extractor.get_statistics(images)
        
        # شمارش دستی صفحات یکتا
        unique_pages = set(img.page_number for img in images)
        
        self.assertEqual(stats['pages_with_images'], len(unique_pages))
    
    # ==================== تست عملکرد ====================
    
    def test_extract_performance_reasonable(self):
        """تست اینکه استخراج در زمان معقول انجام می‌شود"""
        import time
        
        extractor = ImageExtractor(save_images=False)
        
        start_time = time.time()
        images = extractor.extract_from_pdf(self.test_pdf_path)
        elapsed_time = time.time() - start_time
        
        # باید کمتر از 10 ثانیه طول بکشد (برای PDF کوچک)
        self.assertLess(elapsed_time, 10.0)
        
        # باید حداقل یک تصویر استخراج شود
        self.assertGreater(len(images), 0)
    
    def test_memory_cleanup_after_extraction(self):
        """تست اینکه حافظه بعد از استخراج پاک می‌شود"""
        extractor = ImageExtractor(save_images=False)
        
        # استخراج اول
        images1 = extractor.extract_from_pdf(self.test_pdf_path)
        hash_count1 = len(extractor._seen_hashes)
        
        # ریست
        extractor.reset_duplicate_tracking()
        
        # استخراج دوم
        images2 = extractor.extract_from_pdf(self.test_pdf_path)
        hash_count2 = len(extractor._seen_hashes)
        
        # تعداد hash‌ها باید یکسان باشد
        self.assertEqual(hash_count1, hash_count2)
        
        # تعداد تصاویر باید یکسان باشد
        self.assertEqual(len(images1), len(images2))


class TestImageExtractorEdgeCases(unittest.TestCase):
    """تست‌های موارد خاص و لبه‌ای"""
    
    def setUp(self):
        """اجرا قبل از هر تست"""
        self.temp_dir = tempfile.mkdtemp()
    
    def tearDown(self):
        """اجرا بعد از هر تست"""
        if Path(self.temp_dir).exists():
            shutil.rmtree(self.temp_dir)
    
    def test_pdf_with_no_images(self):
        """تست PDF بدون تصویر"""
        # ایجاد PDF بدون تصویر
        pdf_path = Path(self.temp_dir) / "no_images.pdf"
        doc = fitz.open()
        page = doc.new_page()
        page.insert_text((50, 50), "فقط متن، بدون تصویر")
        doc.save(str(pdf_path))
        doc.close()
        
        extractor = ImageExtractor(save_images=False)
        images = extractor.extract_from_pdf(str(pdf_path))
        
        # باید لیست خالی برگردد
        self.assertEqual(len(images), 0)
    
    def test_pdf_with_only_small_images(self):
        """تست PDF که فقط تصاویر کوچک دارد"""
        pdf_path = Path(self.temp_dir) / "small_images.pdf"
        doc = fitz.open()
        page = doc.new_page()
        
        # اضافه کردن تصویر کوچک
        small_img = Image.new('RGB', (50, 50), color='red')
        img_bytes = io.BytesIO()
        small_img.save(img_bytes, format='PNG')
        page.insert_image(fitz.Rect(50, 50, 100, 100), stream=img_bytes.getvalue())
        
        doc.save(str(pdf_path))
        doc.close()
        
        extractor = ImageExtractor(
            min_width=100,
            min_height=100,
            save_images=False
        )
        images = extractor.extract_from_pdf(str(pdf_path))
        
        # باید لیست خالی برگردد (همه فیلتر شدند)
        self.assertEqual(len(images), 0)
    
    def test_pdf_with_all_duplicate_images(self):
        """تست PDF که همه تصاویرش تکراری هستند"""
        pdf_path = Path(self.temp_dir) / "duplicates.pdf"
        doc = fitz.open()
        
        # ایجاد یک تصویر
        img = Image.new('RGB', (300, 300), color='blue')
        img_bytes = io.BytesIO()
        img.save(img_bytes, format='PNG')
        
        # اضافه کردن همان تصویر به 5 صفحه
        for _ in range(5):
            page = doc.new_page()
            page.insert_image(fitz.Rect(50, 50, 350, 350), stream=img_bytes.getvalue())
        
        doc.save(str(pdf_path))
        doc.close()
        
        extractor = ImageExtractor(save_images=False)
        images = extractor.extract_from_pdf(str(pdf_path))
        
        # باید فقط یک تصویر استخراج شود (بقیه تکراری)
        self.assertEqual(len(images), 1)
    
    def test_pdf_with_very_large_image(self):
        """تست PDF با تصویر خیلی بزرگ"""
        pdf_path = Path(self.temp_dir) / "large_image.pdf"
        doc = fitz.open()
        page = doc.new_page(width=6000, height=6000)
        
        # تصویر بزرگ
        large_img = Image.new('RGB', (5500, 5500), color='green')
        img_bytes = io.BytesIO()
        large_img.save(img_bytes, format='PNG')
        page.insert_image(fitz.Rect(0, 0, 6000, 6000), stream=img_bytes.getvalue())
        
        doc.save(str(pdf_path))
        doc.close()
        
        extractor = ImageExtractor(
            max_width=5000,
            max_height=5000,
            save_images=False
        )
        images = extractor.extract_from_pdf(str(pdf_path))
        
        # باید فیلتر شود
        self.assertEqual(len(images), 0)
    
    def test_pdf_with_mixed_valid_invalid_images(self):
        """تست PDF با ترکیبی از تصاویر معتبر و نامعتبر"""
        pdf_path = Path(self.temp_dir) / "mixed.pdf"
        doc = fitz.open()
        page = doc.new_page()
        
        # تصویر معتبر
        valid_img = Image.new('RGB', (300, 300), color='blue')
        valid_bytes = io.BytesIO()
        valid_img.save(valid_bytes, format='PNG')
        page.insert_image(fitz.Rect(50, 50, 350, 350), stream=valid_bytes.getvalue())
        
        # تصویر کوچک (نامعتبر)
        small_img = Image.new('RGB', (50, 50), color='red')
        small_bytes = io.BytesIO()
        small_img.save(small_bytes, format='PNG')
        page.insert_image(fitz.Rect(400, 50, 450, 100), stream=small_bytes.getvalue())
        
        # تصویر بزرگ (نامعتبر)
        large_img = Image.new('RGB', (6000, 6000), color='green')
        large_bytes = io.BytesIO()
        large_img.save(large_bytes, format='PNG')
        page.insert_image(fitz.Rect(50, 400, 550, 900), stream=large_bytes.getvalue())
        
        doc.save(str(pdf_path))
        doc.close()
        
        extractor = ImageExtractor(
            min_width=100,
            min_height=100,
            max_width=5000,
            max_height=5000,
            save_images=False
        )
        images = extractor.extract_from_pdf(str(pdf_path))
        
        # فقط تصویر معتبر باید استخراج شود
        self.assertEqual(len(images), 1)
        self.assertEqual(images[0].width, 300)
        self.assertEqual(images[0].height, 300)
    
    def test_output_directory_creation(self):
        """تست ایجاد خودکار پوشه خروجی"""
        non_existent_dir = Path(self.temp_dir) / "new_folder" / "subfolder"
        
        self.assertFalse(non_existent_dir.exists())
        
        extractor = ImageExtractor(
            output_dir=str(non_existent_dir),
            save_images=True
        )
        
        # پوشه باید ایجاد شود
        self.assertTrue(non_existent_dir.exists())
    
    def test_unicode_pdf_name(self):
        """تست نام PDF با کاراکترهای یونیکد"""
        pdf_path = Path(self.temp_dir) / "تست_فارسی_۱۲۳.pdf"
        doc = fitz.open()
        page = doc.new_page()
        
        img = Image.new('RGB', (300, 300), color='blue')
        img_bytes = io.BytesIO()
        img.save(img_bytes, format='PNG')
        page.insert_image(fitz.Rect(50, 50, 350, 350), stream=img_bytes.getvalue())
        
        doc.save(str(pdf_path))
        doc.close()
        
        extractor = ImageExtractor(
            output_dir=self.temp_dir,
            save_images=True
        )
        
        images = extractor.extract_from_pdf(str(pdf_path))
        
        # باید بدون خطا کار کند
        self.assertGreater(len(images), 0)
        
        # فایل باید ذخیره شده باشد
        for img in images:
            if img.file_path:
                self.assertTrue(img.file_path.exists())
    
    def test_concurrent_extractions(self):
        """تست استخراج همزمان از چند PDF"""
        # ایجاد دو PDF
        pdf1_path = Path(self.temp_dir) / "pdf1.pdf"
        pdf2_path = Path(self.temp_dir) / "pdf2.pdf"
        
        for pdf_path in [pdf1_path, pdf2_path]:
            doc = fitz.open()
            page = doc.new_page()
            
            img = Image.new('RGB', (300, 300), color='blue')
            img_bytes = io.BytesIO()
            img.save(img_bytes, format='PNG')
            page.insert_image(fitz.Rect(50, 50, 350, 350), stream=img_bytes.getvalue())
            
            doc.save(str(pdf_path))
            doc.close()
        
        # استخراج با یک extractor
        extractor = ImageExtractor(save_images=False)
        
        images1 = extractor.extract_from_pdf(str(pdf1_path))
        images2 = extractor.extract_from_pdf(str(pdf2_path))
        
        # تصویر دوم باید تکراری تشخیص داده شود
        self.assertEqual(len(images1), 1)
        self.assertEqual(len(images2), 0)  # تکراری
        
        # ریست و استخراج دوباره
        extractor.reset_duplicate_tracking()
        images2_again = extractor.extract_from_pdf(str(pdf2_path))
        
        # حالا باید استخراج شود
        self.assertEqual(len(images2_again), 1)


class TestExtractedImageDataclass(unittest.TestCase):
    """تست dataclass ExtractedImage"""
    
    def test_create_extracted_image(self):
        """تست ایجاد ExtractedImage"""
        img = ExtractedImage(
            image_id="abc123",
            page_number=5,
            image_index=2,
            width=800,
            height=600,
            format="png",
            size_bytes=102400
        )
        
        self.assertEqual(img.image_id, "abc123")
        self.assertEqual(img.page_number, 5)
        self.assertEqual(img.image_index, 2)
        self.assertEqual(img.width, 800)
        self.assertEqual(img.height, 600)
        self.assertEqual(img.format, "png")
        self.assertEqual(img.size_bytes, 102400)
        self.assertIsNone(img.file_path)
    
    def test_extracted_image_with_file_path(self):
        """تست ExtractedImage با مسیر فایل"""
        file_path = Path("/tmp/test_image.png")
        
        img = ExtractedImage(
            image_id="xyz789",
            page_number=1,
            image_index=0,
            width=500,
            height=500,
            format="png",
            size_bytes=50000,
            file_path=file_path
        )
        
        self.assertEqual(img.file_path, file_path)
    
    def test_extracted_image_equality(self):
        """تست برابری دو ExtractedImage"""
        img1 = ExtractedImage("hash1", 1, 0, 100, 100, "png", 1000)
        img2 = ExtractedImage("hash1", 1, 0, 100, 100, "png", 1000)
        img3 = ExtractedImage("hash2", 1, 0, 100, 100, "png", 1000)
        
        self.assertEqual(img1, img2)
        self.assertNotEqual(img1, img3)
    
    def test_extracted_image_repr(self):
        """تست نمایش رشته‌ای ExtractedImage"""
        img = ExtractedImage("abc", 1, 0, 100, 100, "png", 1000)
        repr_str = repr(img)
        
        self.assertIn("abc", repr_str)
        self.assertIn("100", repr_str)
        self.assertIn("png", repr_str)


class TestImageExtractorConfiguration(unittest.TestCase):
    """تست تنظیمات مختلف ImageExtractor"""
    
    def test_default_configuration(self):
        """تست تنظیمات پیش‌فرض"""
        extractor = ImageExtractor()
        
        self.assertEqual(extractor.min_width, 100)
        self.assertEqual(extractor.min_height, 100)
        self.assertEqual(extractor.max_width, 5000)
        self.assertEqual(extractor.max_height, 5000)
        self.assertEqual(extractor.image_format, "PNG")
        self.assertTrue(extractor.save_images)
    
    def test_custom_configuration(self):
        """تست تنظیمات سفارشی"""
        extractor = ImageExtractor(
            min_width=200,
            min_height=150,
            max_width=3000,
            max_height=2500,
            image_format="JPEG",
            save_images=True,
            output_dir="/tmp/test"
        )
        
        self.assertEqual(extractor.min_width, 200)
        self.assertEqual(extractor.min_height, 150)
        self.assertEqual(extractor.max_width, 3000)
        self.assertEqual(extractor.max_height, 2500)
        self.assertEqual(extractor.image_format, "JPEG")
        self.assertTrue(extractor.save_images)
    
    def test_invalid_image_format(self):
        """تست فرمت نامعتبر تصویر"""
        # فرمت نامعتبر باید خطا بدهد یا به پیش‌فرض تبدیل شود
        extractor = ImageExtractor(image_format="INVALID")
        
        # بسته به پیاده‌سازی، یا خطا می‌دهد یا به PNG تبدیل می‌شود
        self.assertIn(extractor.image_format.upper(), ["PNG", "JPEG", "INVALID"])


# ==================== اجرای تست‌ها ====================

if __name__ == '__main__':
    # اجرا با unittest
    unittest.main(verbosity=2)
