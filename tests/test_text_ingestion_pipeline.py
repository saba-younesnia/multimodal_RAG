"""
تست‌های مربوط به IngestionPipeline

چرایی کلی تست‌ها:
هدف تست‌ها بررسی این موضوع است که:
- ترتیب اجرای لودرها و پیش‌پردازش‌ها درست انجام می‌شود
- اگر لودری شکست بخورد، لودر بعدی امتحان می‌شود
- پیش‌پردازش همیشه روی خروجی اعمال می‌شود
- ساختار خروجی خط لوله قابل پیش‌بینی و یکنواخت است

این تست‌ها تضمین می‌کنند «رفتار» سیستم تغییر نکند، حتی اگر توسعه‌دهنده‌ها
لودر یا پیش‌پردازش جدیدی اضافه کنند.
"""

from pathlib import Path
import sys

project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))


from src.ingestion.text_ingestion_pipeline import IngestionPipeline


def test_pipeline_load_and_preprocess():
    """
    تست اصلی pipeline

    هدف:
    - اطمینان از اینکه لودر درست کار می‌کند
    - پیش‌پردازش اجرا می‌شود
    - نتیجه درست در خروجی قرار می‌گیرد
    """

    # لودر نمونه — لودر همیشه متن ثابت برمی‌گرداند
    def fake_loader(path: Path) -> str:
        # چرایی:
        # این لودر فقط برای تست ساخته شده تا ورودی ثابت بدهد،
        # چون ما نمی‌خواهیم وابستگی به فایل واقعی داشته باشیم.
        return "متن اولیه"

    # پیش‌پردازش نمونه — متن را uppercase نمی‌کنیم، چون فارسی است.
    # در اینجا یک پیش‌پردازش ساده انجام می‌دهیم.
    def fake_preprocessor(text: str) -> str:
        # چرایی:
        # این پیش‌پردازش فقط نقش «تغییر متن» را بازی می‌کند تا بتوانیم
        # مطمئن شویم که مرحلهٔ preprocess واقعاً اجرا شده است.
        return text.replace("اولیه", "پردازش‌شده")

    pipeline = IngestionPipeline(
        loaders=[fake_loader],
        preprocessors=[fake_preprocessor],
    )

    # اجرای pipeline
    results = pipeline.run([Path("test.txt")])

    # انتظار داریم یک سند پردازش‌شده داشته باشیم
    assert len(results) == 1
    assert results[0] == "متن پردازش‌شده"


def test_pipeline_skips_unreadable_files():
    """
    تست: اگر لودر نتواند فایل را بخواند، آن فایل باید حذف شود

    چرایی:
    ingestion نباید خروجی‌های ناقص تولید کند.
    بنابراین اگر هیچ لودری موفق نشد، سند باید کنار گذاشته شود.
    """

    def loader_returns_empty(path: Path) -> str:
        return ""

    def dummy_preprocessor(text: str) -> str:
        return text

    pipeline = IngestionPipeline(
        loaders=[loader_returns_empty],
        preprocessors=[dummy_preprocessor],
    )

    results = pipeline.run([Path("invalid.txt")])

    # چون متن خوانده نشده، خروجی باید خالی باشد
    assert results == []
