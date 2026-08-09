import numpy as np
from typing import List, Dict, Any
import json


class VectorStore:
    """
    A simple vector store for storing and searching embedding vectors.

    This class implements a lightweight in-memory vector database.
    It stores embedding vectors together with their metadata and retrieves
    the closest vectors to a given query vector.
    """

    def __init__(self, dim: int):
        """
        Initialize the vector store.

        Args:
            dim (int): The dimensionality of the vectors (e.g. 384).
                       This value must match the output dimension of the
                       embedding model.
        """
        self.dim = dim

        # Store the embedding vectors.
        self.vectors: np.ndarray = None

        # Store metadata associated with each vector.
        self.metadatas: List[Dict[str, Any]] = []

    def add(self, vectors: np.ndarray, metadatas: List[Dict[str, Any]]) -> None:
        """
        Add new vectors and their metadata to the vector store.

        Args:
            vectors (np.ndarray): Array containing the new embedding vectors.
            metadatas (List[Dict]): Metadata dictionaries associated with
                                    each vector.
        """
        if self.vectors is None:
            self.vectors = vectors
        else:
            self.vectors = np.vstack([self.vectors, vectors])

        self.metadatas.extend(metadatas)

    def search(self, query_vector: np.ndarray, k: int = 5) -> List[Dict[str, Any]]:
        """
        Find the closest vectors to a query vector.

        Args:
            query_vector (np.ndarray): The embedding vector of the query.
            k (int): Number of top results to return.

        Returns:
            List[Dict[str, Any]]: A list of the top k results containing
                                  similarity scores and metadata.
        """

        if self.vectors is None:
            return []

        # Since the vectors are normalized, dot product equals cosine similarity.
        scores = np.dot(self.vectors, query_vector.T)

        # Get the indices of the k highest scores.
        top_indices = np.argsort(scores, axis=0)[-k:][::-1]

        results = []
        for idx in top_indices:
            if isinstance(idx, np.ndarray):
                idx = idx[0]

            results.append({
                "score": float(scores[idx].item()),
                "metadata": self.metadatas[idx]
            })

        return results

    def save(self, path: str) -> None:
        """
        Save vectors and metadata to disk.
        """
        np.save(f"{path}_vectors1.npy", self.vectors)

        with open(f"{path}_metadatas1.json", "w", encoding="utf-8") as f:
            json.dump(self.metadatas, f, ensure_ascii=False)

    @classmethod
    def load(cls, path: str, dim: int) -> "VectorStore":
        """
        Load vectors and metadata from disk.
        """
        vectors = np.load(f"{path}_vectors.npy")

        with open(f"{path}_metadatas1.json", "r", encoding="utf-8") as f:
            metadatas = json.load(f)

        store = cls(dim)
        store.vectors = vectors
        store.metadatas = metadatas

        return store