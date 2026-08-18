import os
import json
import sys
from pathlib import Path

project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

from src.ingestion.table_extractor import TableExtractor 

def run_extractor_test(pdf_path: str, output_dir: str):
    print(f"--- Starting table extraction test for: {pdf_path} ---")
    
    # ساخت پوشه خروجی در صورت عدم وجود
    os.makedirs(output_dir, exist_ok=True)
    
    # ایجاد یک نمونه از کلاس استخراج‌کننده
    extractor = TableExtractor()
    doc_id = "test_doc_001"
    
    print("\n[1] Extracting tables (extract_tables)...")
    # فراخوانی متد اصلی برای استخراج تمام جداول موجود در PDF
    tables = extractor.extract_tables(pdf_path, doc_id=doc_id)
    
    # بررسی اینکه آیا جدولی استخراج شده است یا خیر
    if not tables:
        print("No tables found in this PDF, or the tables were invalid.")
        return

    print(f"Successfully extracted {len(tables)} table(s).")
    
    # استخراج اولین جدول برای بررسی جزئیات خروجی‌ها
    first_table = tables[0]
    print("\n--- Checking outputs for the first table ---")
    
    print("\n[2] DataFrame sample (first 5 rows):")
    # نمایش DataFrame که برای پردازش‌های تحلیلی و عددی مناسب است
    df = first_table['dataframe']
    print(df.head())
    
    print("\n[3] Generated Markdown sample:")
    # نمایش فرمت Markdown که برای درک ساختار جدول توسط LLMها ایده‌آل است
    print(first_table['markdown'])
    
    print("\n[4] Generated Summary sample:")
    # نمایش خلاصه متنی که حاوی متادیتا و مقادیر نمونه برای Embedding و Semantic Search است
    print(first_table['summary'])
    
    print("\n[5] Testing RAG Chunks generation (to_rag_chunks)...")
    # تبدیل لیست جداول به چانک‌های استاندارد برای ذخیره در Vector Database
    chunks = extractor.to_rag_chunks(tables)
    print(f"Generated {len(chunks)} chunk(s).")
    if chunks:
        print("First chunk text sample:")
        print(chunks[0]['text'])
        print("First chunk metadata:")
        print(json.dumps(chunks[0]['metadata'], indent=2, ensure_ascii=False))

    print(f"\n[6] Saving 3 output formats in directory: {output_dir} ...")
    # ذخیره موازی جداول در سه پوشه مجزا (csv, markdown, json)
    extractor.save_tables(tables, output_dir=output_dir)
    
    print("\n--- Test finished. Please check the output directory. ---")

if __name__ == "__main__":
    # آدرس فایل PDF دلخواه خود را اینجا قرار دهید
    MY_PDF_PATH = "tests/pic_test.pdf" 
    # مسیر ذخیره‌سازی فایل‌های خروجی تست
    OUTPUT_DIRECTORY = "tests/test_output_tables"
    
    if os.path.exists(MY_PDF_PATH):
        run_extractor_test(MY_PDF_PATH, OUTPUT_DIRECTORY)
    else:
        print(f"Error: PDF file not found at '{MY_PDF_PATH}'. Please check the path.")
