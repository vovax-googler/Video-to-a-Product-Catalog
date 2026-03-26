# BigQuery Setup & Queries

## BigQuery Initial Setup

Run these queries in the BigQuery console to set up the required resources.

### 1. Create a BigQuery connection to Vertex AI

Create a connection in your project (replace with your connection name):

```sql
-- Create connection via BigQuery UI or bq CLI
-- Connection ID example: us.my_connection
```

### 2. Create object tables

Object tables allow BigQuery to reference images stored in GCS.

```sql
-- Object table for product images
CREATE OR REPLACE EXTERNAL TABLE `<PROJECT>.<DATASET>.images`
WITH CONNECTION `<LOCATION>.<CONNECTION>`
OPTIONS (
  uris = ['gs://<BUCKET>/<PREFIX>/images/*'],
  object_metadata = 'SIMPLE'
);

-- Object table for video frames
CREATE OR REPLACE EXTERNAL TABLE `<PROJECT>.<DATASET>.video_frames`
WITH CONNECTION `<LOCATION>.<CONNECTION>`
OPTIONS (
  uris = ['gs://<BUCKET>/<PREFIX>/VideoFrames/*'],
  object_metadata = 'SIMPLE'
);
```

### 3. Create remote models

```sql
-- Gemini model for item detection (ML.GENERATE_TEXT)
CREATE OR REPLACE MODEL `<PROJECT>.<DATASET>.gemini_flash`
REMOTE WITH CONNECTION `<PROJECT>.<LOCATION>.<CONNECTION>`
OPTIONS (endpoint = 'gemini-2.5-flash');

-- Multimodal embedding model for vector search (ML.GENERATE_EMBEDDING)
CREATE OR REPLACE MODEL `<PROJECT>.<DATASET>.multimodal_embedding_model`
REMOTE WITH CONNECTION `<PROJECT>.<LOCATION>.<CONNECTION>`
OPTIONS (endpoint = 'multimodalembedding@001');
```

### 4. Test embedding generation

```sql
SELECT *
FROM ML.GENERATE_EMBEDDING(
    MODEL `<PROJECT>.<DATASET>.multimodal_embedding_model`,
    (
        SELECT *
        FROM `<PROJECT>.<DATASET>.video_frames`
        WHERE uri = 'gs://<BUCKET>/<PREFIX>/VideoFrames/<FOLDER>/frame_000001.jpg'
    ),
    STRUCT(TRUE AS flatten_json_output)
);
```

---

## Video Analysis Queries

### Table Schema

Table: `<PROJECT>.<DATASET>.video_frame_matches`

| Column | Type | Description |
|--------|------|-------------|
| video_id | STRING | Unique run ID (folder name with timestamp) |
| video_name | STRING | Original uploaded filename |
| frame_number | INT64 | 1-based frame sequence |
| video_time_seconds | INT64 | Timestamp in video (seconds) |
| video_time | STRING | Timestamp formatted as HH:MM:SS |
| frame_gcs_uri | STRING | GCS path to the frame image |
| product_handle | STRING | Matched product slug |
| product_title | STRING | Matched product name |
| product_type | STRING | e.g. "Apparel" |
| vendor | STRING | Product vendor |
| price | STRING | Product price |
| match_image_gcs_uri | STRING | GCS path to matched product image |
| distance | FLOAT64 | Cosine distance (lower = more similar) |
| match_rank | INT64 | Rank within the frame (1 = best match) |

---

### Create table (auto-created by the app, but here for reference)

```sql
CREATE TABLE IF NOT EXISTS `<PROJECT>.<DATASET>.video_frame_matches` (
  video_id STRING,
  video_name STRING,
  frame_number INT64,
  video_time_seconds INT64,
  video_time STRING,
  frame_gcs_uri STRING,
  product_handle STRING,
  product_title STRING,
  product_type STRING,
  vendor STRING,
  price STRING,
  match_image_gcs_uri STRING,
  distance FLOAT64,
  match_rank INT64
);
```

### All unique products detected in a video

```sql
SELECT
  product_handle,
  product_title,
  product_type,
  price,
  MIN(distance) AS best_distance,
  COUNT(DISTINCT frame_number) AS frames_appeared_in
FROM `<PROJECT>.<DATASET>.video_frame_matches`
WHERE video_id = 'YOUR_VIDEO_ID'
  AND match_rank = 1
GROUP BY product_handle, product_title, product_type, price
ORDER BY best_distance ASC;
```

### When each product first and last appeared

```sql
SELECT
  product_handle,
  product_title,
  MIN(video_time_seconds) AS first_seen_seconds,
  MIN(video_time) AS first_seen,
  MAX(video_time_seconds) AS last_seen_seconds,
  MAX(video_time) AS last_seen,
  COUNT(DISTINCT frame_number) AS total_frames
FROM `<PROJECT>.<DATASET>.video_frame_matches`
WHERE video_id = 'YOUR_VIDEO_ID'
  AND match_rank = 1
GROUP BY product_handle, product_title
ORDER BY first_seen_seconds ASC;
```

### Full timeline — which product appeared at each frame

```sql
SELECT
  frame_number,
  video_time,
  video_time_seconds,
  product_handle,
  product_title,
  price,
  distance,
  frame_gcs_uri
FROM `<PROJECT>.<DATASET>.video_frame_matches`
WHERE video_id = 'YOUR_VIDEO_ID'
  AND match_rank = 1
ORDER BY frame_number ASC;
```

### Product appearances with time ranges (grouped consecutive frames)

```sql
WITH ranked AS (
  SELECT
    frame_number,
    video_time_seconds,
    video_time,
    product_handle,
    product_title,
    distance,
    frame_number - ROW_NUMBER() OVER (
      PARTITION BY product_handle ORDER BY frame_number
    ) AS grp
  FROM `<PROJECT>.<DATASET>.video_frame_matches`
  WHERE video_id = 'YOUR_VIDEO_ID'
    AND match_rank = 1
)
SELECT
  product_handle,
  product_title,
  MIN(video_time) AS segment_start,
  MAX(video_time) AS segment_end,
  MIN(video_time_seconds) AS start_seconds,
  MAX(video_time_seconds) AS end_seconds,
  COUNT(*) AS frames_in_segment,
  ROUND(AVG(distance), 4) AS avg_distance
FROM ranked
GROUP BY product_handle, product_title, grp
ORDER BY start_seconds ASC;
```

### Confident matches only (distance < 0.3)

```sql
SELECT
  product_handle,
  product_title,
  MIN(video_time) AS first_seen,
  MAX(video_time) AS last_seen,
  COUNT(DISTINCT frame_number) AS frames_count,
  ROUND(AVG(distance), 4) AS avg_distance,
  ROUND(MIN(distance), 4) AS best_distance
FROM `<PROJECT>.<DATASET>.video_frame_matches`
WHERE video_id = 'YOUR_VIDEO_ID'
  AND match_rank = 1
  AND distance < 0.3
GROUP BY product_handle, product_title
ORDER BY best_distance ASC;
```

### Compare across multiple videos

```sql
SELECT
  product_handle,
  product_title,
  COUNT(DISTINCT video_id) AS videos_appeared_in,
  ARRAY_AGG(DISTINCT video_name) AS video_names,
  ROUND(MIN(distance), 4) AS best_distance
FROM `<PROJECT>.<DATASET>.video_frame_matches`
WHERE match_rank = 1
GROUP BY product_handle, product_title
HAVING COUNT(DISTINCT video_id) > 1
ORDER BY videos_appeared_in DESC;
```

### Summary stats for a video

```sql
SELECT
  video_name,
  COUNT(DISTINCT frame_number) AS total_frames,
  COUNT(DISTINCT product_handle) AS unique_products,
  COUNT(*) AS total_matches,
  ROUND(MIN(distance), 4) AS best_match_distance,
  ROUND(AVG(distance), 4) AS avg_distance
FROM `<PROJECT>.<DATASET>.video_frame_matches`
WHERE video_id = 'YOUR_VIDEO_ID'
  AND match_rank = 1
GROUP BY video_name;
```

### List all analyzed videos

```sql
SELECT
  video_id,
  video_name,
  COUNT(DISTINCT frame_number) AS frames,
  COUNT(DISTINCT product_handle) AS products_found,
  MIN(video_time) AS start_time,
  MAX(video_time) AS end_time
FROM `<PROJECT>.<DATASET>.video_frame_matches`
WHERE match_rank = 1
GROUP BY video_id, video_name
ORDER BY video_id DESC;
```

### Delete a video analysis run

```sql
DELETE FROM `<PROJECT>.<DATASET>.video_frame_matches`
WHERE video_id = 'YOUR_VIDEO_ID';
```
