import sys
from pathlib import Path

# اضافه کردن مسیر پروژه به sys.path
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

from src.vectorization.text_embedder import Embedder
import numpy as np

def test_embedder_manual():
    print("--- Embedding test begins---")
    
    # ۱. ایجاد نمونه از کلاس
    # نکته: اگر مدل را دانلود کرده‌اید، این خط باید بدون اینترنت اجرا شود
    try:
        embedder = Embedder()
        print("✅ model downloaded/retrieved successfuly.")
    except Exception as e:
        print(f"❌ Failur in model download/retrive: {e}")
        return

    # ۲. تعریف ورودی‌های نمونه (داده‌های ساختگی)
    sample_texts = [
        "هوش مصنوعی علمی است که به ماشین‌ها قدرت تفکر می‌دهد.",
        "پایتون یک زبان برنامه‌نویسی محبوب است.",
        "من عاشق نوشتن کد هستم."
    ]

    print(f"number of input texts: {len(sample_texts)}")

    # ۳. اجرای تابع امبدینگ
    embeddings = embedder.embed_texts(sample_texts)

    # ۴. بررسی خروجی
    print("-" * 30)
    print(f"type of output data: {type(embeddings)}")
    print(f"shppe of output data: {embeddings.shape}")
    print("-" * 30)
    
    # توضیح شکل آرایه:
    # اگر خروجی (3, 384) باشد، یعنی:
    # ۳: تعداد متن‌ها
    # ۳۸۴: تعداد ابعاد بردار (بسته به مدل انتخابی)
    
    print("showing the first vector: ")
    print(embeddings[0][:5])
    
    # ۵. تست نرمال‌سازی (اختیاری)
    # چون در کد normalize_embeddings=True بود، طول هر بردار باید ۱ باشد
    vector_length = np.linalg.norm(embeddings[0])
    print(f"length of first vector: {vector_length:.4f}")

if __name__ == "__main__":
    test_embedder_manual()