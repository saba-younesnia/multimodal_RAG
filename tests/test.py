from src.vectorization.text_embedder import Embedder


def main():
    # شبیه‌سازی chunk های پروژه
    chunks = [
        {
            "id": "74888ed0-6acd-4a13-a248-f645be262250",
            "text": (
                "Article 1 Subject-matter and objectives. "
                "This Regulation lays down rules relating to "
                "the protection of natural persons with regard "
                "to the processing of personal data."
            ),
            "language": "en",
            "source": "data/raw/celex.pdf",
            "page": 2
        },
        {
            "id": "1ffcc0f7-64a3-4e94-9465-c36485b49c23",
            "text": (
                "Article 3 Territorial scope. "
                "This Regulation applies to the processing "
                "of personal data in the context of the "
                "activities of an establishment of a controller."
            ),
            "language": "en",
            "source": "data/raw/celex.pdf",
            "page": 3
        }
    ]

    # فقط متن chunk ها را جدا می‌کنیم
    texts = [chunk["text"] for chunk in chunks]

    # ساخت embedder
    embedder = Embedder()

    # گرفتن embedding ها
    embeddings = embedder.embed_texts(texts)

    # چاپ نتایج
    print("Number of chunks:", len(texts))
    print("Embedding shape:", embeddings.shape)
    print("\nFirst embedding (first 10 values):")
    print(embeddings[0][:10])

    print("\nSecond embedding (first 10 values):")
    print(embeddings[1][:10])


if __name__ == "__main__":
    main()
