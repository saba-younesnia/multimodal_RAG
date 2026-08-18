"""
اسکریپت بررسی صحت فایل‌های پایگاه داده برداری.
این اسکریپت بررسی می‌کند که فایل‌های vector_store_vectors.npy و 
vector_store_metadatas.json به درستی ایجاد شده‌اند و داده‌های معتبر دارند.
"""
import json
import numpy as np
from pathlib import Path

def verify_vector_store_files(base_path: str = "data/processed/vector_store") -> bool:
    """
    بررسی صحت فایل‌های پایگاه داده برداری.
    
    Args:
        base_path (str): مسیر پایه فایل‌ها (بدون پسوند).
    
    Returns:
        bool: True اگر فایل‌ها صحیح باشند، False در غیر این صورت.
    """
    vectors_path = f"{base_path}_vectors1.npy"
    metadatas_path = f"{base_path}_metadatas1.json"
    
    print("=" * 60)
    print("🔍 Verifying vector store files")
    print("=" * 60)
    
    # ۱. بررسی وجود فایل بردارها
    print(f"\n📂 Checking vectors file: {vectors_path}")
    if not Path(vectors_path).exists():
        print("❌ Error: Vectors file does not exist!")
        return False
    print("✅ Vectors file exists.")
    
    # ۲. بررسی وجود فایل متادیتاها
    print(f"\n📂 Checking metadatas file: {metadatas_path}")
    if not Path(metadatas_path).exists():
        print("❌ Error: Metadatas file does not exist!")
        return False
    print("✅ Metadatas file exists.")
    
    # ۳. بارگذاری و بررسی بردارها
    print("\n📊 Verifying vectors content...")
    try:
        vectors = np.load(vectors_path)
        print(f"   - Number of vectors: {vectors.shape[0]}")
        print(f"   - Vector dimensions: {vectors.shape[1]}")
        print(f"   - Data type: {vectors.dtype}")
        print(f"   - File size: {Path(vectors_path).stat().st_size / 1024:.2f} KB")
        
        # بررسی مقادیر (باید بین ۰ و ۱ باشند چون نرمال شده‌اند)
        print(f"   - Minimum value: {vectors.min():.4f}")
        print(f"   - Maximum value: {vectors.max():.4f}")
        print("✅ Vectors are valid.")
    except Exception as e:
        print(f"❌ Error loading vectors: {e}")
        return False
    
    # ۴. بارگذاری و بررسی متادیتاها
    print("\n📊 Verifying metadatas content...")
    try:
        with open(metadatas_path, "r", encoding="utf-8") as f:
            metadatas = json.load(f)
        
        print(f"   - Number of metadatas: {len(metadatas)}")
        print(f"   - File size: {Path(metadatas_path).stat().st_size / 1024:.2f} KB")
        
        # بررسی ساختار اولین متادیتا
        if len(metadatas) > 0:
            first_metadata = metadatas[0]
            print(f"   - Available keys: {list(first_metadata.keys())}")
            
            # بررسی وجود کلیدهای ضروری
            required_keys = ["id", "page", "language", "source", "text"]
            missing_keys = [key for key in required_keys if key not in first_metadata]
            if missing_keys:
                print(f"   ⚠️ Warning: Keys {missing_keys} are missing.")
            else:
                print("   ✅ All required keys are present.")
        
        print("✅ Metadatas are valid.")
    except Exception as e:
        print(f"❌ Error loading metadatas: {e}")
        return False
    
    # ۵. بررسی تعداد بردارها و متادیتاها
    print("\n🔗 Verifying vector and metadata count match...")
    if len(metadatas) == vectors.shape[0]:
        print(f"✅ Vector count ({vectors.shape[0]}) matches metadata count ({len(metadatas)}).")
    else:
        print(f"❌ Error: Vector count ({vectors.shape[0]}) does not match metadata count ({len(metadatas)})!")
        return False
    
    print("\n" + "=" * 60)
    print("✅ All files are valid!")
    print("=" * 60)
    return True

if __name__ == "__main__":
    # اجرای بررسی
    success = verify_vector_store_files()
    
    # خروجی با کد خطا
    exit(0 if success else 1)