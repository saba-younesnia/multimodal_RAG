### PDF Document Loading

The ingestion pipeline starts by loading PDF documents using `pdfplumber`.
The loader extracts text page by page and preserves metadata including:

- Extracted text content
- Page number
- Original document path

This page-level metadata enables downstream processing such as chunking,
embedding generation, and document retrieval.

### Text Chunking

The ingestion pipeline supports multiple chunking strategies:

- Sentence-based splitting for preserving semantic boundaries
- Paragraph-based splitting for document structure preservation
- Recursive chunking with configurable overlap for RAG retrieval optimization

The chunking module also includes basic language detection and is designed
to integrate with downstream embedding and indexing components.

### Text Ingestion Pipeline

The ingestion layer transforms raw PDF documents into structured text chunks ready for downstream embedding and retrieval.

The current pipeline:

* Loads PDF documents page by page
* Splits text using configurable chunking strategies
* Removes duplicate chunks
* Detects the language of each chunk
* Preserves document and page-level traceability
* Stores processed chunks as JSON for downstream processing

Each chunk retains metadata such as its source document, page number, language, and unique document/chunk identifiers.

```text
PDF
 │
 ▼
PDF Loader
 │
 ▼
Text Chunking
 │
 ▼
Deduplication & Language Detection
 │
 ▼
Metadata Enrichment
 │
 ▼
Structured JSON
 │
 ▼
Embedding & Retrieval
```

This separation between ingestion and downstream vectorization keeps the pipeline modular and makes intermediate processing results easier to inspect, test, and reuse.

### Image Extractor

The ingestion layer also supports extracting embedded images from PDF documents, enabling the system to preserve visual content alongside extracted text.

The image extraction component provides:

Configurable image size filtering to reduce irrelevant icons and small graphics
Duplicate detection using content hashes
Standardized image filenames for reproducible processing
Image metadata including dimensions, format, file size, page number, and bounding box
Optional persistence of extracted images for downstream multimodal processing

This design prepares the ingestion layer for multimodal retrieval, where both textual and visual content can be processed by downstream embedding and indexing components.

### Image Extractor Pipeline

The image ingestion pipeline extends the system beyond text-only RAG:

Extracts embedded images from PDF documents
Filters images by configurable dimensions
Removes duplicate images using content hashing
Preserves image metadata such as page number, dimensions, format, and bounding box
Saves extracted images using deterministic filenames
Processes multiple PDF files in a directory
Provides extraction statistics for monitoring and debugging

This design provides a clean separation between document ingestion, data preparation, and the downstream vectorization and retrieval layers, making the system easier to test, extend, and maintain.

### Extraction approach evolution

An initial table-specific extraction approach (table_extractor.py) was implemented and evaluated. While it worked for simpler table layouts, it was less robust for complex PDF structures. The project therefore evolved toward a layout-aware extraction pipeline using unstructured with the hi_res strategy, allowing text, tables, and images to be processed within a unified workflow.

## Intelligent Document Extraction (Final Extraction Approach)

The ingestion layer includes an intelligent PDF extraction pipeline built around [`Unstructured`](https://github.com/Unstructured-IO/unstructured). It uses layout-aware processing to handle different document elements within the same PDF rather than treating the document as plain text.

### Key capabilities

* **Layout-aware PDF processing** using the `hi_res` strategy
* **Table extraction** with CSV and Markdown outputs
* **Image and figure extraction** with page-level identifiers
* **Text extraction** grouped by page
* **Recursive text chunking** with configurable chunk size and overlap
* **Language detection** for generated text chunks
* **Metadata preservation** including page number, source document, language, and document ID
* **Duplicate chunk filtering** to reduce redundant content
* **Structured JSON output** for downstream indexing and retrieval

### Extraction flow

```text
PDF
 │
 ▼
Unstructured / Layout Analysis
 │
 ├── Tables ──► CSV + Markdown
 │
 ├── Images ──► Image Files
 │
 └── Text ────► Recursive Chunking
                    │
                    ▼
              Language Detection
                    │
                    ▼
             Metadata Enrichment
                    │
                    ▼
              JSON Chunks
```

### Why this approach

The initial table-specific extraction approach was not sufficiently reliable for the target documents. The intelligent extractor was introduced after evaluating a layout-aware extraction approach that provided better results for tables. The same extraction strategy was then extended to process **tables, images, and text through a single PDF processing workflow**.

This provides a stronger foundation for the later **embedding, indexing, and multimodal retrieval** stages of the RAG pipeline.

### Output structure

A processed document produces structured outputs such as:

```text
output/
├── tables_csv/
├── tables_md/
├── images/
└── <document>_chunks.json
```

Each text chunk contains traceability metadata:

> **Current scope:** This component focuses on document extraction and preprocessing. Embedding generation, vector storage, and retrieval are handled by subsequent stage

### Text Vectorization

The vectorization layer converts extracted document chunks into dense numerical representations for semantic search and retrieval.

The current implementation uses `SentenceTransformer` with the `all-MiniLM-L6-v2` model and produces normalized embeddings as NumPy arrays.

**Key characteristics:**

* Batch text embedding using Sentence Transformers
* Normalized embeddings for similarity-based retrieval
* NumPy-based output for efficient downstream processing
* Local model loading to support reproducible execution without requiring an internet connection at runtime

This component is designed to integrate with the project's vector store and retrieval pipeline in the next stage of development.

## Vectorization

The vectorization layer converts extracted document content into searchable vector representations.

### Text Embeddings

Text chunks are embedded using **Sentence Transformers** with `all-MiniLM-L6-v2`.

* 384-dimensional text embeddings
* Normalized embeddings for similarity search
* Local model loading for reproducible, offline execution

### Text Vector Store

A lightweight NumPy-based vector store provides the initial semantic search layer.

* In-memory storage of text embeddings and metadata
* Cosine-similarity search with configurable top-k results
* Metadata preserved alongside each embedding
* Simple persistence and reload support

### Image Embeddings

Images are embedded using **CLIP (`clip-vit-base-patch32`)**.

* 512-dimensional image embeddings
* L2-normalized representations
* Batch processing support
* GPU acceleration when available
* Local model loading

### Image Vector Store

A dedicated vector store manages image embeddings using **scikit-learn's `NearestNeighbors`** with cosine distance.

* Persistent embedding and metadata storage
* Efficient top-k nearest-neighbor search
* Cosine similarity scoring
* Rebuildable search index after loading

### Current Architecture

```text
PDF Documents
      │
      ▼
Ingestion
(Text / Tables / Images)
      │
      ▼
Chunking
      │
      ▼
┌───────────────────────┐
│     Vectorization     │
│                       │
│  Text → Embeddings    │
│  Image → Embeddings   │
└───────────┬───────────┘
            │
      ┌─────┴─────┐
      ▼           ▼
Text Vector   Image Vector
   Store          Store
      │           │
      └─────┬─────┘
            ▼
      Semantic Search
```

### Indexing Pipelines

The indexing layer connects the embedding components with the searchable vector stores.

Text Indexing

The text indexing pipeline:

Loads previously processed document chunks.
Extracts text and metadata.
Generates text embeddings.
Builds the vector index.
Persists the vector store.
Executes a sample similarity query to validate retrieval.
Image Indexing

The image indexing pipeline:

Discovers supported images recursively.
Initializes the image embedding model and vector store.
Generates embeddings in batches.
Associates embeddings with image metadata.
Persists the image vector index.

Batch processing is used to avoid repeatedly loading the embedding model and to make better use of available CPU/GPU resources.

Retrieval

The current indexing workflows support similarity-based retrieval over both text and image representations.

Text retrieval returns similarity scores together with document metadata, including the originating page. Image retrieval maintains the connection between vector results and their source image files.

This provides the foundation for a future multimodal RAG layer capable of combining textual and visual evidence.

### Engineering Highlights

The project is structured around several principles relevant to production-oriented AI systems:

Modularity — ingestion, vectorization, and indexing are separated into dedicated packages.
Traceability — embeddings retain metadata linking results back to their source documents and images.
Batch processing — image embeddings are generated in batches for better resource utilization.
Persistence — vector stores can be saved and reused rather than rebuilt for every search.
Incremental development — functionality is introduced through focused feature branches and atomic commits.
Extensibility — the architecture is designed to accommodate additional modalities and retrieval components.

### Technology Stack
Python
FastAPI
PyMuPDF
pdfplumber
NumPy
Sentence-transformer / embedding models
CLIP-based image embeddings
Local vector storage
Git / GitHub
Development Roadmap

### Planned extensions include:

Table-aware vectorization and indexing
Multimodal retrieval
Unified text/image/table retrieval
RAG generation layer
Evaluation of retrieval quality
Automated testing and CI/CD
Production-oriented API and deployment
Project Status

The project is under active development.

The current implementation covers the core ingestion, text/image vectorization, and indexing foundations. Table vectorization and the higher-level multimodal RAG layer are planned as subsequent development stages.
