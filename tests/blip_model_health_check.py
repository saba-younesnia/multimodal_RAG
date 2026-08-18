from transformers import BlipProcessor, BlipForConditionalGeneration
from PIL import Image

# 1. مسیر پوشه محلی مدل شما
model_path = "./models/blip-image-captioning-large"

print("Loading model from local directory...")
processor = BlipProcessor.from_pretrained(model_path)
model = BlipForConditionalGeneration.from_pretrained(model_path)

# 3. بارگذاری تصویر
image_path = "tests/crowded_street.jpg"

try:
    raw_image = Image.open(image_path).convert('RGB')
except FileNotFoundError:
    print(f"Error: تصویر '{image_path}' پیدا نشد.")
    exit()

print("Generating caption...")
# 4. آماده‌سازی تصویر
inputs = processor(raw_image, return_tensors="pt")

# 5. تولید کپشن با پارامترهای بهینه‌شده برای کاهش توهم و افزایش دقت
out = model.generate(
    **inputs,
    max_new_tokens=50,          # جلوگیری از تولید متن بیش از حد طولانی و رفع هشدارها
    num_beams=5,                # بررسی 5 مسیر مختلف برای پیدا کردن منطقی‌ترین جمله (بسیار موثر)
    repetition_penalty=1.5,     # جریمه کردن کلمات تکراری برای جلوگیری از جملات بی‌معنی
    length_penalty=1.0          # کنترل طول جمله (مقدار 1.0 نرمال است)
)

# 6. تبدیل خروجی
caption = processor.decode(out[0], skip_special_tokens=True)

print("\n--- نتیجه ---")
print("Caption:", caption)
