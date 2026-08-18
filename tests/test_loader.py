import sys
from pathlib import Path

project_root = Path(__file__).parent.parent  # Navigate up to the project root
sys.path.append(str(project_root))

# ایمپورت کردن تابعی که نوشتیم
from src.ingestion.pdf_loader import load_pdf
import json

# ۱. تعیین مسیر یک فایل PDF واقعی
# به جای آدرس زیر، آدرس یک فایل PDF که در کامپیوترتان وجود دارد را بگذارید
pdf_path = "C:\\Users\\HP\\Desktop\\enterprise-doc-intelligence\\tests\\test.pdf"

documents = load_pdf(pdf_path)

print(documents)