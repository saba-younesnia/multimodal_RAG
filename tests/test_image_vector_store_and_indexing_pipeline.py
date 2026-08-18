"""
prototype_test.py

Prototype level validation for:
    1. ImageVectorStore
    2. Image Indexing Pipeline
    3. Real image search

Purpose:
    This file is NOT a production test suite.
    It is a practical validation tool during prototyping.
"""

import time
import shutil
from pathlib import Path
from typing import List, Dict, Any

import numpy as np


# ============================================================
# Project Path Configuration
# ============================================================

import sys
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.append(str(PROJECT_ROOT))


from src.vectorization.image_vector_store import ImageVectorStore
from src.indexing.image_indexing_pipeline import run_image_indexing_pipeline

# ============================================================
# Global Paths
# ============================================================

TEST_VECTOR_STORE_DIR = PROJECT_ROOT / "data" / "prototype_test_vector_store"

IMAGES_DIR = (
    PROJECT_ROOT /
    "data" /
    "ai_extracted_output" /
    "images"
)

VECTOR_STORE_DIR = (
    PROJECT_ROOT /
    "data" /
    "vector_store"
)


# ============================================================
# Helper Functions
# ============================================================

def create_fake_embedding(index: int, dim: int = 512):
    """
    ساخت embedding مصنوعی برای تست منطقی Vector Store.

    چرا؟
    چون در Unit Test نمی‌خواهیم CLIP را وارد کنیم.
    هدف فقط تست منطق KNN است.
    """

    vector = np.zeros(dim)

    vector[index] = 1.0

    return vector



def clean_directory(path: Path):
    """
    پاک کردن داده‌های تست قبلی.
    """

    if path.exists():
        shutil.rmtree(path)



# ============================================================
# Prototype Tester
# ============================================================

class PrototypeTester:


    def __init__(self):

        self.results = []



    def log_result(
        self,
        test_name: str,
        success: bool,
        message: str = ""
    ):

        status = "PASS" if success else "FAIL"

        self.results.append(
            {
                "test": test_name,
                "status": status,
                "message": message
            }
        )


        symbol = "✅" if success else "❌"

        print(
            f"{symbol} {test_name}"
        )

        if message:
            print(
                f"   {message}"
            )



    # ========================================================
    # TEST 1
    # Vector Store Unit Test
    # ========================================================


    def test_vector_store(self):

        print("\n")
        print("=" * 70)
        print("TEST 1 : ImageVectorStore Unit Test")
        print("=" * 70)



        try:

            # --------------------------------------------
            # Clean previous test data
            # --------------------------------------------

            clean_directory(
                TEST_VECTOR_STORE_DIR
            )


            store = ImageVectorStore(
                storage_path=str(TEST_VECTOR_STORE_DIR)
            )



            # --------------------------------------------
            # Initial State
            # --------------------------------------------

            assert store.embeddings.shape == (
                0,
                512
            )

            assert len(store.metadata) == 0

            assert store.is_fitted is False



            # --------------------------------------------
            # Create fake embeddings
            # --------------------------------------------

            embeddings = np.array(
                [
                    create_fake_embedding(0),
                    create_fake_embedding(1),
                    create_fake_embedding(2),
                ]
            )



            metadata = [

                {
                    "image_id": "cat",
                    "file_path": "cat.jpg"
                },

                {
                    "image_id": "dog",
                    "file_path": "dog.jpg"
                },

                {
                    "image_id": "car",
                    "file_path": "car.jpg"
                }

            ]



            # --------------------------------------------
            # Add Images
            # --------------------------------------------

            store.add_images(
                embeddings,
                metadata
            )


            assert len(store.embeddings) == 3

            assert len(store.metadata) == 3

            assert store.is_fitted is True



            # --------------------------------------------
            # Search Test
            # --------------------------------------------


            query = create_fake_embedding(0)


            results = store.search(
                query,
                top_k=3
            )


            assert len(results) == 3


            # نزدیک‌ترین باید خودش باشد

            assert (
                results[0]["image_id"]
                ==
                "cat"
            )


            assert np.isclose(
                results[0]["similarity_score"],
                1.0
            )



            # --------------------------------------------
            # Metadata Copy Test
            # --------------------------------------------


            results[0]["new_field"] = "test"


            assert (
                "new_field"
                not in store.metadata[0]
            )



            # --------------------------------------------
            # Save Test
            # --------------------------------------------


            store.save()



            save_file = (
                TEST_VECTOR_STORE_DIR /
                "image_index.pkl"
            )


            assert save_file.exists()



            # --------------------------------------------
            # Load Test
            # --------------------------------------------


            new_store = ImageVectorStore(
                storage_path=str(TEST_VECTOR_STORE_DIR)
            )


            new_store.load()



            assert len(
                new_store.embeddings
            ) == 3


            assert len(
                new_store.metadata
            ) == 3


            assert (
                new_store.is_fitted
                is True
            )



            self.log_result(
                "ImageVectorStore Unit Test",
                True,
                "add/search/save/load works correctly"
            )


        except Exception as e:


            self.log_result(
                "ImageVectorStore Unit Test",
                False,
                str(e)
            )


# ============================================================
# Additional Imports For Integration Test
# ============================================================

from src.indexing.image_indexing_pipeline import (
    run_image_indexing_pipeline
)



# ============================================================
# TEST 2
# Real Image Indexing Pipeline Test
# ============================================================


class PrototypeTester(PrototypeTester):


    def test_image_indexing_pipeline(self):

        print("\n")
        print("=" * 70)
        print("TEST 2 : Image Indexing Pipeline Integration Test")
        print("=" * 70)


        try:


            # ------------------------------------------------
            # Check Images Directory
            # ------------------------------------------------

            if not IMAGES_DIR.exists():

                raise FileNotFoundError(
                    f"Images directory not found: {IMAGES_DIR}"
                )



            image_files = [

                p for p in IMAGES_DIR.rglob("*")

                if p.suffix.lower()
                in {
                    ".jpg",
                    ".jpeg",
                    ".png"
                }

            ]



            if len(image_files) == 0:

                raise RuntimeError(
                    "No images found for pipeline test"
                )



            print(
                f"Found {len(image_files)} images"
            )



            # ------------------------------------------------
            # Run Complete Pipeline
            # ------------------------------------------------


            start_time = time.time()


            vector_store, image_paths, embeddings, metadata = (
              run_image_indexing_pipeline(
              images_dir=str(IMAGES_DIR),
              vector_store_dir=str(VECTOR_STORE_DIR)
              )
            )


            elapsed = time.time() - start_time



            # ------------------------------------------------
            # Validate Returned Vector Store
            # ------------------------------------------------


            assert vector_store is not None



            assert (
                vector_store.is_fitted
                is True
            )



            # تعداد embeddingها باید برابر تصاویر باشد

            assert (

                len(vector_store.embeddings)

                ==

                len(image_files)

            )



            # تعداد metadata ها

            assert (

                len(vector_store.metadata)

                ==

                len(image_files)

            )



            print(
                f"Pipeline processed "
                f"{len(image_files)} images"
            )


            print(
                f"Pipeline time: "
                f"{elapsed:.2f} seconds"
            )



            self.log_result(

                "Image Indexing Pipeline",

                True,

                (
                    f"{len(image_files)} images indexed "
                    f"in {elapsed:.2f}s"
                )

            )



        except Exception as e:


            self.log_result(

                "Image Indexing Pipeline",

                False,

                str(e)

            )


# ============================================================
# TEST 3
# Load Saved Vector Store Test
# ============================================================


class PrototypeTester(PrototypeTester):


    def test_saved_index_loading(self):

        print("\n")
        print("=" * 70)
        print("TEST 3 : Saved Index Loading Test")
        print("=" * 70)


        try:


            store = ImageVectorStore(
                storage_path=str(VECTOR_STORE_DIR)
            )


            index_file = (
                VECTOR_STORE_DIR /
                "pdf_images_index.pkl"
            )


            if not index_file.exists():

                raise FileNotFoundError(
                    f"Index file not found: {index_file}"
                )



            store.load(
                "pdf_images_index.pkl"
            )



            assert (
                store.is_fitted
                is True
            )


            assert (
                len(store.embeddings)
                >
                0
            )


            assert (
                len(store.metadata)
                ==
                len(store.embeddings)
            )



            print(
                f"Loaded embeddings: "
                f"{len(store.embeddings)}"
            )



            self.loaded_store = store



            self.log_result(

                "Saved Index Loading",

                True,

                (
                    f"{len(store.embeddings)} "
                    "vectors restored"
                )

            )



        except Exception as e:


            self.log_result(

                "Saved Index Loading",

                False,

                str(e)

            )





# ============================================================
# TEST 4
# Real Image Search Test
# ============================================================


class PrototypeTester(PrototypeTester):


    def test_real_image_search(self):


        print("\n")
        print("=" * 70)
        print("TEST 4 : Real Image Search Test")
        print("=" * 70)



        try:


            if not hasattr(
                self,
                "loaded_store"
            ):

                raise RuntimeError(
                    "Vector store is not loaded"
                )



            # --------------------------------------------
            # Import Embedder
            # --------------------------------------------

            from src.vectorization.image_embedder import (
                ImageEmbedder
            )



            embedder = ImageEmbedder()



            # --------------------------------------------
            # Select Query Image
            # --------------------------------------------


            image_files = [

                p for p in IMAGES_DIR.rglob("*")

                if p.suffix.lower()
                in {
                    ".jpg",
                    ".jpeg",
                    ".png"
                }

            ]



            if len(image_files) == 0:

                raise RuntimeError(
                    "No images available"
                )



            query_image = image_files[0]



            print(
                "Query Image:"
            )

            print(
                query_image
            )



            # --------------------------------------------
            # Create Query Embedding
            # --------------------------------------------


            query_embedding = (
                embedder
                .get_embedding(
                    str(query_image)
                )
            )



            # --------------------------------------------
            # Search
            # --------------------------------------------


            results = (
                self.loaded_store
                .search(
                    query_embedding,
                    top_k=5
                )
            )



            assert (
                len(results)
                >
                0
            )



            print("\nTop Results:")
            print("-" * 50)



            for i, item in enumerate(results,1):


                print(
                    f"{i}. "
                    f"{item.get('image_id')}"
                )


                print(
                    f"   Path: "
                    f"{item.get('file_path')}"
                )


                print(
                    f"   Similarity: "
                    f"{item.get('similarity_score'):.4f}"
                )


                print()



            # اولین نتیجه معمولا باید خودش باشد

            assert (

                results[0]["file_path"]

                ==

                str(query_image)

            )



            self.log_result(

                "Real Image Search",

                True,

                (
                    "Query image successfully "
                    "retrieved"
                )

            )



        except Exception as e:


            self.log_result(

                "Real Image Search",

                False,

                str(e)

            )





# ============================================================
# Final Report
# ============================================================


class PrototypeTester(PrototypeTester):


    def print_report(self):


        print("\n")
        print("=" * 70)
        print("PROTOTYPE TEST REPORT")
        print("=" * 70)



        total = len(
            self.results
        )


        passed = sum(

            1

            for r in self.results

            if r["status"] == "PASS"

        )



        failed = total - passed



        for result in self.results:


            symbol = (
                "✅"
                if result["status"] == "PASS"
                else
                "❌"
            )


            print(
                f"{symbol} "
                f"{result['test']}"
            )



        print("-" * 70)


        print(
            f"TOTAL : {total}"
        )


        print(
            f"PASSED : {passed}"
        )


        print(
            f"FAILED : {failed}"
        )


        print("=" * 70)





# ============================================================
# Main Runner
# ============================================================


def main():


    tester = PrototypeTester()



    start = time.time()



    # Unit Test
    tester.test_vector_store()



    # Real Pipeline
    tester.test_image_indexing_pipeline()



    # Load Saved Index
    tester.test_saved_index_loading()



    # Real Search
    tester.test_real_image_search()



    total_time = (
        time.time()
        -
        start
    )



    print(
        f"\nTotal Prototype Test Time: "
        f"{total_time:.2f} seconds"
    )



    tester.print_report()





if __name__ == "__main__":


    main()