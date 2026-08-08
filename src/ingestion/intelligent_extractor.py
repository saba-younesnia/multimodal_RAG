import os
import json
import uuid
from pathlib import Path
from unstructured.partition.pdf import partition_pdf
from unstructured.documents.elements import Table, Image
import pandas as pd
from PIL import Image as PILImage
import io
import pytesseract
import unstructured_pytesseract
from langdetect import detect
import sys

project_root = Path(__file__).parent.parent.parent
sys.path.append(str(project_root))

# Import the chunking function used by the ingestion pipeline.
from src.ingestion.chunking import chunk_text

tesseract_path = r'C:\Program Files\Tesseract-OCR\tesseract.exe'
pytesseract.pytesseract.tesseract_cmd = tesseract_path
unstructured_pytesseract.pytesseract.tesseract_cmd = tesseract_path

from table_extractor import TableExtractor

def process_pdf_with_ai(pdf_path: str, output_dir: str):
    """
    Process a PDF using visual layout analysis and text chunking.
    """
    output_path = Path(output_dir)
    pdf_name = Path(pdf_path).stem

    # Create the required output directories.
    (output_path / "tables_md").mkdir(parents=True, exist_ok=True)
    (output_path / "tables_csv").mkdir(parents=True, exist_ok=True)
    (output_path / "images").mkdir(parents=True, exist_ok=True)
    (output_path / "texts").mkdir(parents=True, exist_ok=True)

    print(f"Processing {pdf_name} with 'hi_res' strategy...")

    elements = partition_pdf(
        filename=pdf_path,
        strategy="hi_res", 
        extract_images_in_pdf=True, 
        infer_table_structure=True, 
    )

    table_count = 0
    image_count = 0
    text_count = 0
    page_texts_dict = {}
    table_converter = TableExtractor() 

    for element in elements:
        page_num = element.metadata.page_number
        
        if isinstance(element, Table):
            table_count += 1
            table_id = f"{pdf_name}_p{element.metadata.page_number}_t{table_count}"
            
            df = pd.read_html(io.StringIO(element.metadata.text_as_html), header=0)[0]
            
            csv_path = output_path / "tables_csv" / f"{table_id}.csv"
            df.to_csv(csv_path, index=False)
            
            markdown = table_converter.table_to_markdown(df)
            summary = table_converter.generate_table_summary(df, page_num=element.metadata.page_number)
            
            md_path = output_path / "tables_md" / f"{table_id}.md"
            md_path.write_text(f"Summary: {summary}\n\n{markdown}", encoding="utf-8")
            print(f"  ✓ Extracted Table: {table_id}")

        elif isinstance(element, Image):
            image_count += 1
            image_id = f"{pdf_name}_p{element.metadata.page_number}_img{image_count}"
            image_path = element.metadata.image_path
            
            if image_path and os.path.exists(image_path):
                img_format = image_path.split('.')[-1]
                img_dest_path = output_path / "images" / f"{image_id}.{img_format}"
                
                pil_image = PILImage.open(image_path)
                pil_image.save(img_dest_path)
                print(f"  ✓ Extracted Image/Figure: {image_id}")
            else:
                print(f"  ! Warning: Image data not found for {image_id}")
        
        else:
            if page_num not in page_texts_dict:
                page_texts_dict[page_num] = []
        
            if element.text:
                page_texts_dict[page_num].append(element.text)
        
    
    extracted_documents = []
    for page_num, text_blocks in page_texts_dict.items():
        combined_text = "\n\n".join(text_blocks)
        extracted_documents.append({
            "text": combined_text,
            "page": page_num,
            "source": pdf_name
        })

    # =========================================================================
    # Integrate with the ingestion pipeline and chunking logic.
    # =========================================================================
    all_chunks = []
    chunk_id = 1
    seen_texts = set()
    document_id = str(uuid.uuid4())

    print("Starting chunking and metadata generation...")
    for doc in extracted_documents:
        text = doc["text"]
        page = doc["page"]
        source = doc["source"]

        chunks = chunk_text(
            text,
            method="recursive",
            max_length=500,
            overlap=50,
        )

        for chunk in chunks:
            if chunk in seen_texts:
                continue

            seen_texts.add(chunk)

            try:
                language = detect(chunk)
            except:
                language = "unknown"

            chunk_obj = {
                "id": chunk_id,
                "text": chunk,
                "page": page,
                "source": source,
                "language": language,
                "document_id": document_id,
            }

            all_chunks.append(chunk_obj)
            chunk_id += 1

    # Save the chunks to a separate JSON file for this PDF.
    json_output_path = output_path / f"{pdf_name}_chunks.json"
    with open(json_output_path, "w", encoding="utf-8") as f:
        json.dump(all_chunks, f, ensure_ascii=False, indent=2)
        
    print(f"  ✓ Saved {len(all_chunks)} chunks to {json_output_path}")


if __name__ == "__main__":
    PDF_FILE = "tests/pic_test.pdf"
    OUTPUT_DIR = "data/ai_extracted_output"

    if not Path(PDF_FILE).exists():
        print(f"Error: PDF file not found at {PDF_FILE}")
    else:
        process_pdf_with_ai(PDF_FILE, OUTPUT_DIR)
        print("\nExtraction and Chunking complete!")