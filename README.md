# Video-to-Catalog Product Search

Turn any video into a shoppable experience. This system automatically recognizes products shown in video content, matches them to your product catalog, and builds an interactive timeline of when each product appears.

Combine your content (videos) with your or your client's shop catalogs -- recognize products in each part of the video, find their matches, and advertise them to users.

## Architecture

```
PHASE 1: CATALOG INGESTION (One-Time Setup)

  Product Catalog ──> Upload Images to GCS ──> Generate Embeddings ──> Store in BigQuery
      (JSON)              (Cloud Storage)      (Vertex AI 1408-dim)   (product_embeddings)


PHASE 2: VIDEO ANALYSIS (Per Video Upload)

  Upload Video
       |
       v
  +-----------+     +------------+     +---------------------------+     +-----------+
  |  FFmpeg   | --> |   GCS      | --> |  BigQuery (single query)  | --> | Results + |
  |  Extract  |     |  Frames    |     |                           |     | Timeline  |
  |  Frames   |     |            |     |  Object Table (read imgs) |     |    UI     |
  |  (N sec)  |     |            |     |  ML.GENERATE_EMBEDDING    |     |           |
  +-----------+     +------------+     |  VECTOR_SEARCH (cosine)   |     +-----------+
                                       +---------------------------+
```

### Key Technologies

- **Vertex AI `multimodalembedding@001`** -- converts images into 1408-dimensional vectors
- **BigQuery `VECTOR_SEARCH()`** -- finds nearest neighbors by cosine distance
- **BigQuery `ML.GENERATE_EMBEDDING`** -- generates embeddings directly from SQL on GCS images
- **BigQuery `ML.GENERATE_TEXT`** -- runs Gemini for item detection with bounding boxes
- **Gemini 2.5 Flash** -- detects individual items in frames for multi-product scenes
- **FFmpeg** (via `imageio-ffmpeg`) -- video frame extraction
- **Flask** -- serves the UI and API endpoints

## Project Structure

```
productsearchdemo/
├── main.py                    # Flask app -- thin route handlers
├── config.py                  # Centralized configuration (reads from env)
├── services/
│   ├── __init__.py            # Exports all service classes
│   ├── search.py              # ProductSearchService -- embeddings + BQ vector search
│   ├── compare.py             # ProductCompareService -- Gemini pairwise comparison
│   ├── video.py               # VideoFrameExtractor -- FFmpeg + GCS upload
│   ├── video_analyzer.py      # VideoAnalyzerService -- batch frame analysis + timeline
│   ├── item_detector.py       # ItemDetectorService -- Gemini item detection + cropping
│   └── catalog.py             # ProductCatalog -- product data + HTML rendering
├── static/
│   └── analyzer.html          # Interactive video analyzer UI
├── setup_product_search.py    # One-time catalog ingestion script
├── queries.md                 # BigQuery setup & analysis queries reference
├── devserver.sh               # Dev server launcher
└── .env                       # Environment variables (not committed)
```

## API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/` | Health check |
| `GET` | `/search` | Image upload form |
| `POST` | `/search` | Vector search -- returns top 10 similar products |
| `GET` | `/catalog` | Product catalog grid |
| `POST` | `/compare` | Gemini pairwise comparison (test only) |
| `GET` | `/extract-frames` | Video upload form |
| `POST` | `/extract-frames` | Extract frames from video, upload to GCS |
| `GET` | `/analyzer` | Interactive video product analyzer UI |
| `POST` | `/analyze-video` | Full pipeline: extract frames, search catalog, build timeline |
| `GET` | `/api/products` | Product catalog JSON for the frontend |
| `POST` | `/detect-items` | Extract frames + Gemini item detection with bounding boxes |

## Setup

### Prerequisites

- Google Cloud project with billing enabled
- APIs enabled: Vertex AI, BigQuery, Cloud Storage
- `gcloud` authenticated
- A **product catalog** -- a JSON file with your products and image URLs
- An **example video** -- any video showcasing products you want to match

### Environment Variables

Create a `.env` file in the project root:

```bash
# Google Cloud Configuration
export GCP_PROJECT_ID="your-project-id"        # GCP project ID
export GCP_LOCATION="us-central1"              # GCP region
export GCS_BUCKET="your-bucket"                # GCS bucket name
export GCS_PREFIX="products_search_demo"       # GCS path prefix for assets
export BQ_DATASET="product_search"             # BigQuery dataset name
export BQ_TABLE="product_embeddings"           # BigQuery table name
```

Optional env vars (have sensible defaults):

| Variable | Default | Description |
|----------|---------|-------------|
| `FRAME_INTERVAL_SECONDS` | `30` | Seconds between extracted video frames |
| `EMBEDDING_MODEL` | `multimodalembedding@001` | Vertex AI embedding model |
| `GEMINI_MODEL` | `gemini-2.5-flash` | Gemini model for item detection |
| `DISTANCE_THRESHOLD` | `0.5` | Max cosine distance for a confident match |
| `CATALOG_PATH` | `./products.json` | Path to product catalog JSON |

### Install Dependencies

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### BigQuery Setup

Create the required BigQuery resources (connection, object tables, remote models). See `queries.md` for the full setup SQL.

### Ingest Products

```bash
source .env
python setup_product_search.py
```

This script:
1. Downloads product images from your catalog and uploads them to GCS
2. Creates a BigQuery dataset and table (`product_search.product_embeddings`)
3. Generates a 1408-dim multimodal embedding for each image via Vertex AI
4. Stores embeddings with product metadata in BigQuery

The script is idempotent -- re-run it to add new products without duplicating existing ones.

### Run the Server

```bash
source .env
./devserver.sh
```

## Usage

### Browser

- **Search:** `http://localhost:3000/search` -- upload an image to find similar products
- **Catalog:** `http://localhost:3000/catalog` -- browse all product images
- **Video Analyzer:** `http://localhost:3000/analyzer` -- upload a video to analyze products with interactive timeline
- **Video Frames:** `http://localhost:3000/extract-frames` -- upload a video to extract frames

### API

```bash
# Vector search by image
curl -X POST -F "image=@photo.jpg" http://localhost:3000/search

# Full video analysis (extract frames + search catalog + build timeline)
curl -X POST -F "video=@clip.mp4" -F "interval=30" -F "top_k=5" http://localhost:3000/analyze-video

# Item detection with Gemini (extract frames + detect items + crop)
curl -X POST -F "video=@clip.mp4" -F "interval=30" http://localhost:3000/detect-items

# Extract video frames only
curl -X POST -F "video=@clip.mp4" -F "interval=30" http://localhost:3000/extract-frames
```

## Disclaimer

This code is provided "as-is" as a demonstration only to illustrate a potential solution. The code does not constitute a Google product or service of any kind, and Google offers no support, warranties, or liability of any kind with its regard. Whoever chooses to use this code accepts all responsibility related to it, including for its implementation, use, and ongoing maintenance. For the avoidance of doubt, this code is not eligible for the Google Open Source Software Vulnerability Rewards Program.
