# Agent Reference — Product Search Demo

Technical reference for understanding the project structure, data flow, and service interactions.

## Overview

A Flask-based product image search system. Uses Vertex AI to generate image embeddings and BigQuery to perform vector similarity search. Also supports Gemini-based image comparison, video frame extraction, video product analysis, and item detection with bounding boxes.

## Data Flow

### 1. Ingestion (one-time setup)

```
products.json
    │
    ▼
setup_product_search.py
    │
    ├── Download images from product catalog CDN
    ├── Upload to GCS: gs://<BUCKET>/<PREFIX>/images/{handle}/{image_id}.jpg
    ├── Generate 1408-dim embedding per image via Vertex AI (multimodalembedding@001)
    └── Insert into BigQuery: <PROJECT>.<DATASET>.product_embeddings
```

**BigQuery schema:**
| Column | Type | Description |
|--------|------|-------------|
| `image_id` | STRING | Unique image identifier |
| `product_handle` | STRING | URL-friendly product slug |
| `product_title` | STRING | Display name |
| `product_type` | STRING | e.g. "Apparel" |
| `vendor` | STRING | Product vendor |
| `price` | STRING | Product price |
| `image_gcs_uri` | STRING | GCS path to uploaded image |
| `embedding` | FLOAT64 REPEATED | 1408-dimensional vector |

### 2. Search (runtime)

```
User uploads image
    │
    ▼
ProductSearchService.search_by_image()
    │
    ├── Generate embedding for uploaded image (Vertex AI)
    ├── Run VECTOR_SEARCH() in BigQuery (cosine distance, top_k=10)
    └── Return ranked results
```

### 3. Video Analysis (runtime)

```
User uploads video
    │
    ▼
VideoFrameExtractor.extract_and_upload()
    │
    ├── Extract frames with ffmpeg
    └── Upload to GCS
    │
    ▼
VideoAnalyzerService.analyze_video_frames()
    │
    ├── BQ ML.GENERATE_EMBEDDING on object table
    ├── BQ VECTOR_SEARCH against product embeddings
    └── Save matches to video_frame_matches table
```

### 4. Item Detection (runtime)

```
User uploads video
    │
    ▼
VideoFrameExtractor.extract_and_upload()
    │
    ├── Extract frames with ffmpeg
    └── Upload to GCS
    │
    ▼
ItemDetectorService.detect_items_in_frames()
    │
    ├── BQ ML.GENERATE_TEXT (Gemini) on object table → bounding box JSON
    ├── Download frames, crop detected items
    └── Upload cropped images to GCS
```

## Service Architecture

```
main.py (Flask routes — thin controllers)
    │
    ├── config.py (Config dataclass — reads from env vars)
    │
    └── services/
          ├── search.py          → ProductSearchService
          │     Uses: Vertex AI MultiModalEmbeddingModel, BigQuery Client
          │
          ├── compare.py         → ProductCompareService
          │     Uses: Vertex AI GenerativeModel (Gemini)
          │
          ├── video.py           → VideoFrameExtractor
          │     Uses: imageio-ffmpeg, GCS Storage Client
          │
          ├── video_analyzer.py  → VideoAnalyzerService
          │     Uses: BigQuery Client (ML.GENERATE_EMBEDDING, VECTOR_SEARCH)
          │
          ├── item_detector.py   → ItemDetectorService
          │     Uses: BigQuery Client (ML.GENERATE_TEXT), GCS Storage Client, PIL
          │
          └── catalog.py         → ProductCatalog
                Uses: Product data from catalog JSON
```

### Route → Service Mapping

| Route | Method | Service | Method Called |
|-------|--------|---------|--------------|
| `/search` | POST | `ProductSearchService` | `search_by_image(image_bytes)` |
| `/compare` | POST | `ProductCompareService` | `compare(image_bytes)` |
| `/extract-frames` | POST | `VideoFrameExtractor` | `extract_and_upload(video_file, interval)` |
| `/analyze-video` | POST | `VideoAnalyzerService` | `analyze_video_frames(...)` |
| `/detect-items` | POST | `ItemDetectorService` | `detect_items_in_frames(...)` |
| `/catalog` | GET | `ProductCatalog` | `build_catalog_html()` |

## GCS Bucket Layout

```
gs://<BUCKET>/
  └── <PREFIX>/
        ├── images/
        │     ├── {product-handle}/
        │     │     ├── {image_id}.jpg
        │     │     └── ...
        │     └── ...
        └── VideoFrames/
              ├── {video-name}_{timestamp}/
              │     ├── frame_000001.jpg
              │     ├── frame_000002.jpg
              │     ├── items/
              │     │     └── crops/
              │     │           ├── frame_001_00:00:00_Item_Name.jpg
              │     │           └── ...
              │     └── ...
              └── ...
```

## Key Dependencies

| Package | Purpose |
|---------|---------|
| `Flask` | Web framework |
| `google-cloud-aiplatform` | Vertex AI embeddings + Gemini |
| `google-cloud-bigquery` | Vector search and ML.GENERATE_TEXT queries |
| `google-cloud-storage` | GCS uploads (images, video frames, crops) |
| `imageio[ffmpeg]` | Bundled ffmpeg binary for frame extraction |
| `Pillow` | Image cropping for detected items |

## Error Handling Pattern

Routes catch exceptions and return JSON errors with appropriate HTTP status codes:
- `400` — Missing or invalid input (no file uploaded, bad interval)
- `500` — Service failures (embedding generation, BQ query, ffmpeg, GCS upload)
