import sys
from pathlib import Path

# Add the project root to the Python path.
# This allows modules inside the src package to be imported.

project_root = Path(__file__).parent.parent.parent
sys.path.append(str(project_root))

import json
import numpy as np
from src.vectorization.text_embedder import Embedder
from src.vectorization.text_vector_store import VectorStore

def main():
    """
    Main function for building the vector database and testing retrieval.

    This script performs the following steps:
    1. Loads previously processed text chunks.
    2. Extracts text and metadata.
    3. Converts text into numerical embeddings.
    4. Stores the embeddings on disk.
    5. Runs a sample search to verify the retrieval workflow.
    """
    # 1. Load chunks from the output of the previous processing stage
    chunks_file_path = "data/processed/chunks1.json"
    print(f"Reading file: {chunks_file_path}")
    with open(chunks_file_path, "r", encoding="utf-8") as f:
        chunks = json.load(f)

    # 2. Extract text and metadata
    texts = [chunk["text"] for chunk in chunks]
    metadatas = [
        {
            "id": chunk["id"],
            "page": chunk["page"],
            "language": chunk["language"],
            "source": chunk["source"],
            "text": chunk["text"]  # Keep the text in metadata for retrieval results
        }
        for chunk in chunks
    ]
    print(f"Number of texts: {len(texts)}")

    # 3. Convert text into embeddings
    print("Building vector embeddings for texts...")
    embedder = Embedder()
    embeddings = embedder.embed_texts(texts)
    print(f"Number of produced vectors: {embeddings.shape[0]}")
    print(f"Dimension of each vector: {embeddings.shape[1]}")

    # 4. Build the vector index and store it
    vector_store = VectorStore(dim=embeddings.shape[1])
    vector_store.add(embeddings, metadatas)
    print("Vector database built successfully.")

    # Save the vector database to disk
    save_path = "data/processed/vector_store"
    vector_store.save(save_path)
    print(f"Vector database path: {save_path}")

    # 5. Test the search functionality
    query = "What rights do users have over their personal data?"
    print(f"\nSearching for query: {query}")
    query_embedding = embedder.embed_texts([query])
    results = vector_store.search(query_embedding, k=3)
    print("Results:")
    for r in results:
        print(f"Similarity score: {r['score']}")
        print(f"Page number: {r['metadata']['page']}")
        print("-" * 50)


if __name__ == "__main__":
    main()