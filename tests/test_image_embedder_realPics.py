import os
import sys
import torch
import numpy as np
from pathlib import Path
from PIL import Image, ImageDraw
import time

project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

# ایمپورت مستقیم کلاس از همان پوشه
from src.vectorization.image_embedder import ImageEmbedder

# ============================================
# تست جامع با 3 تصویر
# ============================================

def test_image_embedder_with_three_images():
    """
    تست کامل عملکرد مدل با 3 تصویر
    """
    
    print("="*70)
    print("🧪 شروع تست جامع ImageEmbedder با 3 تصویر")
    print("="*70)
    
    # 1. بارگذاری مدل
    print("\n📦 مرحله 1: بارگذاری مدل")
    print("-" * 70)
    embedder = ImageEmbedder(model_path="models/clip-vit-base-patch32")
    
    # 2. تعریف مسیرهای تصاویر تست
    test_images = [
        "tests/dog.jpg",
        "tests/car1_image.jpg", 
        "tests/car2_image.jpg"
    ]
    
    # بررسی وجود تصاویر
    print("\n📁 مرحله 2: بررسی وجود تصاویر")
    print("-" * 70)
    for img_path in test_images:
        if Path(img_path).exists():
            print(f"  ✅ {img_path} موجود است")
        else:
            print(f"  ❌ {img_path} یافت نشد!")
            print(f"     لطفاً این فایل را در مسیر جاری قرار دهید.")
    
    # 3. استخراج embeddings
    print("\n🔬 مرحله 3: استخراج Embeddings")
    print("-" * 70)
    embeddings = {}
    
    for img_path in test_images:
        try:
            print(f"\n  📸 در حال پردازش: {img_path}")
            emb = embedder.get_embedding(img_path)
            embeddings[img_path] = emb
            
            print(f"     ✅ شکل embedding: {emb.shape}")
            print(f"     📊 میانگین: {emb.mean():.4f}")
            print(f"     📊 انحراف معیار: {emb.std():.4f}")
            print(f"     📊 مقدار min: {emb.min():.4f}")
            print(f"     📊 مقدار max: {emb.max():.4f}")
            print(f"     📊 نرم L2: {np.linalg.norm(emb):.4f}")
            
        except Exception as e:
            print(f"     ❌ خطا: {e}")
    
    # 4. محاسبه ماتریس شباهت
    print("\n📊 مرحله 4: محاسبه ماتریس شباهت بین تصاویر")
    print("-" * 70)
    
    similarity_matrix = np.zeros((len(test_images), len(test_images)))
    
    for i, img1 in enumerate(test_images):
        for j, img2 in enumerate(test_images):
            if img1 in embeddings and img2 in embeddings:
                sim = embedder.compute_similarity(embeddings[img1], embeddings[img2])
                similarity_matrix[i, j] = sim
    
    print("\n  ماتریس شباهت (Cosine Similarity):")
    print("  " + "-" * 60)
    
    # چاپ header
    header = "        "
    for img in test_images:
        header += f"{Path(img).stem[:12]:>15}"
    print(header)
    
    # چاپ ماتریس
    for i, img1 in enumerate(test_images):
        row = f"  {Path(img1).stem[:12]:>12}"
        for j in range(len(test_images)):
            row += f"{similarity_matrix[i, j]:>15.2%}"
        print(row)
    
    # 5. تحلیل شباهت‌ها
    print("\n🔍 مرحله 5: تحلیل شباهت‌ها")
    print("-" * 70)
    
    pairs = []
    for i in range(len(test_images)):
        for j in range(i+1, len(test_images)):
            if test_images[i] in embeddings and test_images[j] in embeddings:
                sim = similarity_matrix[i, j]
                pairs.append((test_images[i], test_images[j], sim))
    
    pairs.sort(key=lambda x: x[2], reverse=True)
    
    print("\n  🏆 رتبه‌بندی شباهت بین جفت تصاویر:")
    for idx, (img1, img2, sim) in enumerate(pairs, 1):
        print(f"    {idx}. {Path(img1).stem} ↔ {Path(img2).stem}: {sim:.2%}")
    
    # 6. تست جستجوی متنی
    print("\n🔤 مرحله 6: تست جستجوی متنی")
    print("-" * 70)
    
    test_queries = [
        "a photo of a cat",
        "a photo of a dog",
        "a photo of a car",
        "a beautiful landscape",
        "a person smiling"
    ]
    
    print("\n  جستجوی تصاویر با توصیفات متنی:")
    
    for query in test_queries:
        print(f"\n  🔍 Query: '{query}'")
        try:
            query_emb = embedder.get_text_embedding(query)
            
            scores = []
            for img_path in test_images:
                if img_path in embeddings:
                    sim = embedder.compute_similarity(query_emb, embeddings[img_path])
                    scores.append((img_path, sim))
            
            scores.sort(key=lambda x: x[1], reverse=True)
            
            for img_path, score in scores:
                bar = "█" * int(score * 30)
                print(f"     {Path(img_path).stem:>15}: {score:>6.2%} {bar}")
                
        except Exception as e:
            print(f"     ❌ خطا: {e}")
    
    # 7. تحلیل آماری embeddings
    print("\n📈 مرحله 7: تحلیل آماری Embeddings")
    print("-" * 70)
    
    if embeddings:
        all_embeddings = np.array(list(embeddings.values()))
        
        print(f"\n  📊 آمار کلی:")
        print(f"     تعداد تصاویر: {len(embeddings)}")
        print(f"     بعد embedding: {all_embeddings.shape[1]}")
        print(f"     میانگین کل: {all_embeddings.mean():.4f}")
        print(f"     انحراف معیار کل: {all_embeddings.std():.4f}")
        
        # محاسبه فاصله اقلیدسی
        print(f"\n  📏 فاصله اقلیدسی بین embeddings:")
        for i, img1 in enumerate(test_images):
            for j in range(i+1, len(test_images)):
                img2 = test_images[j]
                if img1 in embeddings and img2 in embeddings:
                    dist = np.linalg.norm(embeddings[img1] - embeddings[img2])
                    print(f"     {Path(img1).stem} ↔ {Path(img2).stem}: {dist:.4f}")
    
    # 8. تست عملکرد
    print("\n⚡ مرحله 8: تست عملکرد (Performance)")
    print("-" * 70)
    
    if test_images[0] in embeddings:
        # تست سرعت استخراج embedding
        start_time = time.time()
        for _ in range(10):
            _ = embedder.get_embedding(test_images[0])
        elapsed = time.time() - start_time
        
        print(f"  ⏱️  زمان میانگین استخراج embedding: {elapsed/10:.3f} ثانیه")
        print(f"  🚀 تعداد تصویر در ثانیه: {10/elapsed:.2f}")
    
    # 9. خلاصه نتایج
    print("\n" + "="*70)
    print("✅ خلاصه نتایج تست")
    print("="*70)
    
    print(f"\n  📌 تعداد تصاویر پردازش شده: {len(embeddings)}/{len(test_images)}")
    print(f"  📌 بعد فضای embedding: {512}")
    print(f"  📌 دستگاه محاسباتی: {embedder.device}")
    
    if pairs:
        most_similar = pairs[0]
        least_similar = pairs[-1]
        print(f"\n  🏆 بیشترین شباهت:")
        print(f"     {Path(most_similar[0]).stem} ↔ {Path(most_similar[1]).stem}: {most_similar[2]:.2%}")
        print(f"\n  📉 کمترین شباهت:")
        print(f"     {Path(least_similar[0]).stem} ↔ {Path(least_similar[1]).stem}: {least_similar[2]:.2%}")
    
    print("\n" + "="*70)
    print("🎉 تست با موفقیت به پایان رسید!")
    print("="*70)
    
    return embeddings, similarity_matrix


# ============================================
# تابع کمکی برای ایجاد تصاویر نمونه
# ============================================

def create_sample_images():
    """
    ایجاد 3 تصویر نمونه برای تست (اگر تصاویر وجود ندارند)
    """
    print("🎨 ایجاد تصاویر نمونه برای تست...")
    
    colors = [
        (255, 100, 100),  # قرمز
        (100, 255, 100),  # سبز
        (100, 100, 255)   # آبی
    ]
    
    labels = ["Image 1 - Red", "Image 2 - Green", "Image 3 - Blue"]
    
    for i, (color, label) in enumerate(zip(colors, labels), 1):
        img = Image.new('RGB', (400, 300), color=color)
        draw = ImageDraw.Draw(img)
        
        # رسم یک دایره
        draw.ellipse([100, 75, 300, 225], fill=(255, 255, 255), outline=(0, 0, 0), width=3)
        
        # نوشتن متن
        try:
            draw.text((200, 150), label, fill=(0, 0, 0), anchor="mm")
        except:
            pass
        
        filename = f"test_image_{i}.jpg"
        img.save(filename)
        print(f"  ✅ {filename} ایجاد شد")


# ============================================
# اجرای تست
# ============================================

if __name__ == "__main__":
    # بررسی وجود تصاویر، در غیر این صورت ایجاد تصاویر نمونه
    test_images = ["dog.jpg", "nature.jpg", "crowded_street.jpg"]
    
    if not all(Path(img).exists() for img in test_images):
        print("⚠️  تصاویر تست یافت نشدند. در حال ایجاد تصاویر نمونه...\n")
        create_sample_images()
        print()
    
    # اجرای تست
    embeddings, similarity_matrix = test_image_embedder_with_three_images()
