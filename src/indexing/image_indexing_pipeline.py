import os
from pathlib import Path
import sys

project_root = Path(__file__).parent.parent.parent
sys.path.append(str(project_root))

from src.vectorization.image_embedder import ImageEmbedder
from src.vectorization.image_vector_store import ImageVectorStore

def run_image_indexing_pipeline(images_dir: str, vector_store_dir: str):
    """
    Reads extracted images, processes them, and stores their embeddings
    in a vector store.

    This function provides the integration layer between image extraction
    and image retrieval.
    """
    image_dir_path = Path(images_dir)
    if not image_dir_path.exists():
        print(f"❌ Image path not found: {images_dir}")
        return

    # Collect all supported image files, including images in subdirectories
    valid_extensions = {'.png', '.jpg', '.jpeg'}
    image_paths = [str(p) for p in image_dir_path.rglob("*") if p.suffix.lower() in valid_extensions]

    if not image_paths:
        print("⚠️ No images found to process.")
        return

    print(f"🔍 {len(image_paths)} images found to process.")

    # Initialize the models and vector store once to avoid repeated model loading
    embedder = ImageEmbedder()
    vector_store = ImageVectorStore(storage_path=vector_store_dir)

    # Process images in batches to improve CPU/GPU utilization
    batch_size = 8
    print("⏳ Processing image embeddings...")
    embeddings = embedder.get_embeddings_batch(image_paths, batch_size=batch_size)

    # Generate metadata containing the path and filename for each embedding
    # This metadata links search results back to the original image files
    metadata = []
    for path in image_paths:
        filename = Path(path).name
        metadata.append({
            "image_id": filename.split('.')[0],
            "file_path": path,
            "source": "pdf_extractor"
        })

    # Store the embeddings and associated metadata
    vector_store.add_images(embeddings, metadata)
    vector_store.save("pdf_images_index.pkl")

    print("🎉 Image indexing pipeline completed successfully.")

    return vector_store, image_paths, embeddings, metadata


if __name__ == "__main__":
    # Prevent the pipeline from running automatically when this module is imported
    IMAGES_DIRECTORY = "data/ai_extracted_output/images"
    VECTOR_STORE_DIRECTORY = "data/vector_store"

    run_image_indexing_pipeline(IMAGES_DIRECTORY, VECTOR_STORE_DIRECTORY)