import torch

from transformers import CLIPModel, CLIPProcessor

from PIL import Image

import numpy as np

from pathlib import Path

from typing import List, Tuple, Union


class ImageEmbedder:

    def __init__(self, model_path: str = "models/clip-vit-base-patch32"):

        """
        Load the CLIP model from a local path.

        Args:
            model_path: Path to the directory containing the model files.
        """

        print(f"🔄 Loading model from: {model_path}")

        try:

            # Load the model from the local files only.
            self.model = CLIPModel.from_pretrained(model_path, local_files_only=True)

            self.processor = CLIPProcessor.from_pretrained(model_path, local_files_only=True)

            # Use the GPU if available.
            self.device = "cuda" if torch.cuda.is_available() else "cpu"

            self.model.to(self.device)

            self.model.eval()

            print(f"✅ Model loaded successfully (device: {self.device})")

        except Exception as e:

            print(f"❌ Error loading model: {e}")

            raise

    def load_image(self, image_path: str) -> Image.Image:

        """Load an image."""

        try:

            img = Image.open(image_path).convert('RGB')

            return img

        except Exception as e:

            print(f"❌ Error loading image {image_path}: {e}")

            raise

    def get_embedding(self, image_path: str) -> np.ndarray:

        """
        Extract an embedding from an image.

        Args:
            image_path: Path to the image.

        Returns:
            numpy array with shape (512,)
        """

        img = self.load_image(image_path)

        # Process the image.
        inputs = self.processor(images=img, return_tensors="pt")

        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        # Extract the embedding.
        with torch.no_grad():

            output = self.model.get_image_features(**inputs)

            # If the output is an object, extract the vector from it.
            # The vector is usually available through the 'pooler_output' attribute
            # or directly as a tensor output.
            if hasattr(output, 'pooler_output'):

              image_features = output.pooler_output

            else:

              image_features = output

        # Normalize the embedding.
        image_features = image_features / image_features.norm(dim=-1, keepdim=True)

        return image_features.cpu().numpy().flatten()

    def get_embeddings_batch(self, image_paths: List[str], batch_size: int = 8) -> np.ndarray:

        """
        Extract embeddings from multiple images in batches.

        Args:
            image_paths: List of image paths.
            batch_size: Number of images in each batch.

        Returns:
            numpy array with shape (n_images, 512)
        """

        embeddings = []

        for i in range(0, len(image_paths), batch_size):

            batch_paths = image_paths[i:i + batch_size]

            images = [self.load_image(path) for path in batch_paths]

            # Process the images as a batch.
            inputs = self.processor(images=images, return_tensors="pt", padding=True)

            inputs = {k: v.to(self.device) for k, v in inputs.items()}

            # Extract the embeddings.
            with torch.no_grad():

              output = self.model.get_image_features(**inputs)

              # If the output is an object, extract the vector from it.
              # The vector is usually available through the 'pooler_output' attribute
              # or directly as a tensor output.
              if hasattr(output, 'pooler_output'):

                image_features = output.pooler_output

              else:

                image_features = output

            # Normalize the embeddings.
            batch_features = image_features / image_features.norm(dim=-1, keepdim=True)

            embeddings.append(batch_features.cpu().numpy())

            print(f"✅ Processed: {i + len(batch_paths)}/{len(image_paths)}")

        return np.vstack(embeddings)


    '''def get_text_embedding(self, text: str) -> np.ndarray:

        """
        Extract an embedding from text.

        Args:
            text: Input text (e.g., "a photo of a cat").

        Returns:
            numpy array with shape (512,)
        """

        inputs = self.processor(text=[text], return_tensors="pt", padding=True)

        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.no_grad():

            output = self.model.get_image_features(**inputs)

            # If the output is an object, extract the vector from it.
            # The vector is usually available through the 'pooler_output' attribute
            # or directly as a tensor output.
            if hasattr(output, 'pooler_output'):

              text_features = output.pooler_output

            else:

              text_features = output


        # Normalize the embedding.
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)

        return text_features.cpu().numpy().flatten()


    def compute_similarity(self, emb1: np.ndarray, emb2: np.ndarray) -> float:

        """
        Calculate cosine similarity between two embeddings.

        Args:
            emb1, emb2: embedding vectors

        Returns:
            Similarity score between 0 and 1.
        """

        similarity = np.dot(emb1, emb2) / (np.linalg.norm(emb1) * np.linalg.norm(emb2))

        return float(similarity)


    def find_similar_images(
        self,
        query: Union[str, np.ndarray],
        image_folder: str,
        top_k: int = 5,
        is_text_query: bool = False
    ) -> List[Tuple[str, float]]:

        """
        Find similar images.

        Args:
            query: Image path or text query.
            image_folder: Folder containing the images.
            top_k: Number of top results.
            is_text_query: Whether the query is text.

        Returns:
            List of (image_path, similarity_score).
        """

        # Extract the query embedding.
        if is_text_query:

            print(f"🔍 Text search: '{query}'")

            query_emb = self.get_text_embedding(query)

        else:

            print(f"🔍 Image search: {query}")

            query_emb = self.get_embedding(query)

        # Find all images.
        image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp', '*.webp']

        image_paths = []

        for ext in image_extensions:

            image_paths.extend(Path(image_folder).glob(ext))

        image_paths = [str(p) for p in image_paths]

        if not is_text_query and query in image_paths:

            image_paths.remove(query)

        print(f"📁 Number of images found: {len(image_paths)}")

        # Calculate similarity.
        results = []

        for img_path in image_paths:

            try:

                emb = self.get_embedding(img_path)

                similarity = self.compute_similarity(query_emb, emb)

                results.append((img_path, similarity))

            except Exception as e:

                print(f"⚠️ Error processing {img_path}: {e}")

                continue

        # Sort by similarity score.
        results.sort(key=lambda x: x[1], reverse=True)

        return results[:top_k]


    def search_by_text(self, text: str, image_folder: str, top_k: int = 5) -> List[Tuple[str, float]]:

        """
        Search for images using text.

        Args:
            text: Search text (e.g., "a red car").
            image_folder: Folder containing the images.
            top_k: Number of top results.

        Returns:
            List of (image_path, similarity_score).
        """

        return self.find_similar_images(text, image_folder, top_k, is_text_query=True)'''


# ============================================
# Example usage
# ============================================

'''if __name__ == "__main__":

    # 1. Load the model from a local path.

    embedder = ImageEmbedder(model_path="./models/clip-vit-base-patch32")

    # 2. Extract an embedding from an image.

    print("\n" + "="*50)

    print("📸 Extracting image embedding")

    print("="*50)

    embedding = embedder.get_embedding("test.jpg")

    print(f"Embedding shape: {embedding.shape}")

    print(f"Sample values: {embedding[:5]}")

    # 3. Search for similar images using an image.

    print("\n" + "="*50)

    print("🔍 Searching for similar images (image query)")

    print("="*50)

    similar_images = embedder.find_similar_images(
        query="query.jpg",
        image_folder="./images",
        top_k=5,
        is_text_query=False
    )

    print("\n📊 Results:")

    for i, (path, score) in enumerate(similar_images, 1):

        print(f"  {i}. {Path(path).name}: {score:.2%}")

    # 4. Search for images using text.

    print("\n" + "="*50)

    print("🔍 Searching for images using text")

    print("="*50)

    text_results = embedder.search_by_text(
        text="a photo of a cat",
        image_folder="./images",
        top_k=5
    )

    print("\n📊 Results:")

    for i, (path, score) in enumerate(text_results, 1):

        print(f"  {i}. {Path(path).name}: {score:.2%}")

    # 5. Calculate similarity between two images.

    print("\n" + "="*50)

    print("📏 Calculating similarity between two images")

    print("="*50)

    emb1 = embedder.get_embedding("image1.jpg")

    emb2 = embedder.get_embedding("image2.jpg")

    similarity = embedder.compute_similarity(emb1, emb2)

    print(f"Similarity: {similarity:.2%}")

    # 6. Batch processing (faster for larger numbers of images).

    print("\n" + "="*50)

    print("⚡ Batch processing")

    print("="*50)

    image_paths = [str(p) for p in Path("./images").glob("*.jpg")][:10]

    embeddings = embedder.get_embeddings_batch(image_paths, batch_size=4)

    print(f"Embeddings shape: {embeddings.shape}")'''

