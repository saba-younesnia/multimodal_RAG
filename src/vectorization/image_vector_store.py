import numpy as np
import pickle
from pathlib import Path
from typing import List, Dict, Tuple, Any
from sklearn.neighbors import NearestNeighbors

class ImageVectorStore:
    def __init__(self, storage_path: str = "data/vector_store"):
        """
        How: Initialize the storage path and create it if necessary.
        Why: To keep the indexes available across different application runs (Persistence).
        """
        self.storage_path = Path(storage_path)
        self.storage_path.mkdir(parents=True, exist_ok=True)

        self.embeddings: np.ndarray = np.empty((0, 512)) # CLIP base model embedding size
        self.metadata: List[Dict[str, Any]] = []
        
        # Why: Use brute-force search with cosine distance for accurate similarity search in the vector space.
        # Cosine similarity can be expressed as minimizing cosine distance:
        # 1 - (A · B) / (||A|| ||B||)
        self.index = NearestNeighbors(n_neighbors=5, algorithm='brute', metric='cosine')
        self.is_fitted = False

    def add_images(self, embeddings: np.ndarray, metadata: List[Dict[str, Any]]):
        """
        How: Append the new embeddings to the existing vectors.
        Why: Adding data in batches is more efficient than adding vectors one by one in NumPy.
        """
        if len(embeddings) != len(metadata):
            raise ValueError("Number of vectors and metadatas should be equaled")
            
        if self.embeddings.shape[0] == 0:
            self.embeddings = embeddings
        else:
            # Why: Use vstack to vertically combine two-dimensional arrays.
            self.embeddings = np.vstack([self.embeddings, embeddings])
            
        self.metadata.extend(metadata)
        
        # How: Fit the index again after adding new data.
        # Why: NearestNeighbors needs to be fitted on the complete set of vectors before searching.
        self.index.fit(self.embeddings)
        self.is_fitted = True

    def search(self, query_embedding: np.ndarray, top_k: int = 3) -> List[Dict[str, Any]]:
        """
        How: Find the nearest vectors to the query and return their metadata.
        """
        if not self.is_fitted:
            print("⚠️ The vector store is empty!")
            return []

        # Why: Reshape the query vector to (1, -1) because sklearn expects a two-dimensional input.
        query_embedding = query_embedding.reshape(1, -1)
        
        # How: Retrieve the distances and indexes of the nearest neighbors.
        distances, indices = self.index.kneighbors(query_embedding, n_neighbors=min(top_k, len(self.embeddings)))
        
        results = []
        for dist, idx in zip(distances[0], indices[0]):
            result_item = self.metadata[idx].copy()
            # Why: Convert cosine distance to cosine similarity (Similarity = 1 - Distance).
            result_item['similarity_score'] = 1.0 - dist
            results.append(result_item)
            
        return results

    def save(self, filename: str = "image_index.pkl"):
        """
        Why: Save the complete store as a binary pickle file so images do not need to be processed again.
        """
        save_path = self.storage_path / filename
        with open(save_path, 'wb') as f:
            pickle.dump({'embeddings': self.embeddings, 'metadata': self.metadata}, f)
        print(f"✅ Image index saved to {save_path}.")

    def load(self, filename: str = "image_index.pkl"):
        """
        How: Restore the stored data and rebuild the search index.
        """
        load_path = self.storage_path / filename
        if not load_path.exists():
            print(f"⚠️ File {load_path} not found.")
            return

        with open(load_path, 'rb') as f:
            data = pickle.load(f)
            self.embeddings = data['embeddings']
            self.metadata = data['metadata']
            
            if len(self.embeddings) > 0:
                self.index.fit(self.embeddings)
                self.is_fitted = True
        print(f"✅ Indexes with {len(self.embeddings)} are loaded.")
