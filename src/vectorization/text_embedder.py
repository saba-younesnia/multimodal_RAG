from sentence_transformers import SentenceTransformer
import numpy as np


class Embedder:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        """
        Loads the embedding model.

        Args:
            model_name (str): Hugging Face model name.
                             Since the model is already cached locally,
                             local_files_only=True is enabled to avoid
                             requiring an internet connection.
        """
        # Load the model only from local files to avoid network access.
        self.model = SentenceTransformer(model_name, local_files_only=True)

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        """
        Converts a list of texts into numerical embedding vectors.
        """
        embeddings = self.model.encode(
            texts,
            show_progress_bar=True,
            convert_to_numpy=True,
            normalize_embeddings=True
        )
        return embeddings
