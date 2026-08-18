'''from huggingface_hub import scan_cache_dir

# اسکن کردن کش
hf_cache_info = scan_cache_dir()

# در نسخه‌های قدیمی (مثل 1.4.1)، مسیر کش مستقیماً خودِ آبجکت نیست و باید به صورت زیر دریافت شود
# یا می‌توانیم از ویژگی repos استفاده کنیم که در اکثر نسخه‌ها مشترک است.

print("لیست مدل‌های موجود در کش:")
print("-" * 30)

model_name_to_check = "sentence-transformers/all-MiniLM-L6-v2"
found = False

# استفاده از repos که در نسخه قدیمی هم کار می‌کند
try:
    for repo in hf_cache_info.repos:
        if repo.repo_id == model_name_to_check:
            print(f"✅ مدل '{model_name_to_check}' پیدا شد!")
            # در نسخه قدیمی ممکن است size_on_disk_str نباشد، پس سعی می‌کنیم فقط نام را چاپ کنیم
            print(f"   شناسه: {repo.repo_id}")
            found = True
            break
    
    if not found:
        print(f"❌ مدل '{model_name_to_check}' پیدا نشد.")

except AttributeError:
    print("خطا: ساختار اطلاعات کش با این نسخه قدیمی سازگار نیست.")
    print("پیشنهاد: بهتر است کتابخانه huggingface_hub را آپدیت کنید.")'''

from huggingface_hub import scan_cache_dir

hf_cache_info = scan_cache_dir()
model_name_to_check = "sentence-transformers/all-MiniLM-L6-v2"

print("در حال جستجو برای آدرس مدل...")
print("-" * 30)

for repo in hf_cache_info.repos:
    if repo.repo_id == model_name_to_check:
        print(f"✅ مدل پیدا شد: {repo.repo_id}")
        
        # تلاش برای پیدا کردن آدرس پوشه (در نسخه قدیمی ممکن است repo_path باشد)
        try:
            # این ویژگی معمولاً آدرس پوشه اصلی را می‌دهد
            path = repo.repo_path 
            print(f"📁 آدرس پوشه مدل:\n{path}")
        except AttributeError:
            # اگر repo_path نبود، از روش جایگزین استفاده می‌کنیم
            try:
                path = repo.storage_path
                print(f"📁 آدرس پوشه مدل:\n{path}")
            except AttributeError:
                print("⚠️ نتوانستم آدرس را به صورت خودکار استخراج کنم.")
                print("لطفاً از روش دستی (پایین) استفاده کنید.")
        break