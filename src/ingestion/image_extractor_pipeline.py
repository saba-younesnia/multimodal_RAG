from pathlib import Path
import sys

project_root = Path(__file__).parent.parent.parent
sys.path.append(str(project_root))

from src.ingestion.image_extractor import ImageExtractor

def process_pdf_folder(input_folder: str, output_folder: str):
    """
    Extract images from all PDF files in a folder.
    """
    input_dir = Path(input_folder)

    # Find all PDF files in the folder, regardless of letter case
    pdf_files = list(input_dir.glob("*.[pP][dD][fF]"))

    if not pdf_files:
        print(f"No PDF files found in folder '{input_folder}'.")
        return

    print(f"Found {len(pdf_files)} PDF files. Starting extraction...")

    # Create an image extractor instance
    extractor = ImageExtractor(
        min_width=150,
        min_height=150,
        output_dir=output_folder,
        save_images=True,
        image_format="PNG"
    )

    total_extracted_images = 0

    for pdf_path in pdf_files:
        print(f"\n--- Processing: {pdf_path.name} ---")
        try:
            # Reset duplicate tracking before processing each PDF
            extractor.reset_duplicate_tracking()
            
            # Extract images
            images = extractor.extract_from_pdf(str(pdf_path))
            stats = extractor.get_statistics(images)
            
            total_extracted_images += stats['total_images']
            
            print(f"✓ Extracted {stats['total_images']} images.")
            if stats['total_images'] > 0:
                print(f"   Total size: {stats['total_size_mb']} MB")
                
        except Exception as e:
            print(f"✗ Error processing {pdf_path.name}: {e}")

    print("\n=========================================")
    print(f"Finished! Total images extracted from all files: {total_extracted_images}")
    print("=========================================")


if __name__ == "__main__":
    # 1. Directory containing the PDF files
    INPUT_DIR = "data/pic_test"

    # 2. Directory where extracted images will be saved
    OUTPUT_DIR = "data/extracted_images_pic_test"

    # Run the processing function
    process_pdf_folder(INPUT_DIR, OUTPUT_DIR)
