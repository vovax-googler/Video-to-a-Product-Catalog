# Copyright 2025 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import logging
import time

from google.cloud import bigquery

from config import Config

logger = logging.getLogger(__name__)

BQ_VIDEO_TABLE = "video_frame_matches"
BQ_FRAMES_OBJECT_TABLE = "video_frames"
BQ_EMBEDDING_MODEL = "multimodal_embedding_model"


class VideoAnalyzerService:
    """Searches each video frame against the product catalog and saves results to BigQuery."""

    def __init__(self, config: Config):
        self._config = config
        self._bq_client = bigquery.Client(project=config.project_id)
        self._ensure_table()

    @property
    def full_table_id(self) -> str:
        return f"{self._config.project_id}.{self._config.bq_dataset}.{BQ_VIDEO_TABLE}"

    def _ensure_table(self) -> None:
        """Create the video_frame_matches table if it doesn't exist."""
        schema = [
            bigquery.SchemaField("video_id", "STRING"),
            bigquery.SchemaField("video_name", "STRING"),
            bigquery.SchemaField("frame_number", "INT64"),
            bigquery.SchemaField("video_time_seconds", "INT64"),
            bigquery.SchemaField("video_time", "STRING"),
            bigquery.SchemaField("frame_gcs_uri", "STRING"),
            bigquery.SchemaField("product_handle", "STRING"),
            bigquery.SchemaField("product_title", "STRING"),
            bigquery.SchemaField("product_type", "STRING"),
            bigquery.SchemaField("vendor", "STRING"),
            bigquery.SchemaField("price", "STRING"),
            bigquery.SchemaField("match_image_gcs_uri", "STRING"),
            bigquery.SchemaField("distance", "FLOAT64"),
            bigquery.SchemaField("match_rank", "INT64"),
        ]

        table_ref = bigquery.Table(self.full_table_id, schema=schema)
        self._bq_client.create_table(table_ref, exists_ok=True)
        logger.info(f"Table {self.full_table_id} ready")

    def analyze_video_frames(
        self,
        video_id: str,
        video_name: str,
        frames: list[dict],
        top_k: int = 5,
    ) -> dict:
        """Search all frames against the product catalog in a single BQ query.

        Uses ML.GENERATE_EMBEDDING on the object table to embed frames directly
        in BigQuery, then pipes into VECTOR_SEARCH — no GCS download or
        per-frame Vertex AI calls needed.
        """
        # Build a lookup from GCS URI to frame metadata
        frame_lookup = {f["url"]: f for f in frames}
        gcs_folder = frames[0]["url"].rsplit("/", 1)[0]

        dataset = f"{self._config.project_id}.{self._config.bq_dataset}"
        object_table = f"{dataset}.{BQ_FRAMES_OBJECT_TABLE}"
        embedding_model = f"{dataset}.{BQ_EMBEDDING_MODEL}"
        product_table = self._config.bq_full_table

        query = f"""
            SELECT
                query.uri AS frame_uri,
                base.product_handle,
                base.product_title,
                base.product_type,
                base.vendor,
                base.price,
                base.image_gcs_uri,
                distance
            FROM VECTOR_SEARCH(
                TABLE `{product_table}`,
                'embedding',
                (
                    SELECT uri, ml_generate_embedding_result AS embedding
                    FROM ML.GENERATE_EMBEDDING(
                        MODEL `{embedding_model}`,
                        (
                            SELECT *
                            FROM `{object_table}`
                            WHERE uri LIKE '{gcs_folder}/%'
                        ),
                        STRUCT(TRUE AS flatten_json_output)
                    )
                ),
                top_k => {top_k},
                distance_type => 'COSINE'
            )
            ORDER BY query.uri, distance
        """

        logger.info(f"  Running batch embedding + vector search for {len(frames)} frames...")
        t0 = time.time()
        query_results = list(self._bq_client.query(query).result())
        bq_query_time = round(time.time() - t0, 2)
        logger.info(f"  BQ embedding + search: {bq_query_time}s ({len(query_results)} matches)")

        # Convert BQ results to rows for insert, assigning ranks per frame
        rows_to_insert = []
        # Group results by frame URI
        from collections import defaultdict
        matches_by_uri = defaultdict(list)
        for row in query_results:
            matches_by_uri[row.frame_uri].append(row)

        for uri, matches in matches_by_uri.items():
            frame = frame_lookup.get(uri)
            if not frame:
                logger.warning(f"  Unknown frame URI in results: {uri}")
                continue
            # Matches are already sorted by distance from the query
            for rank, match in enumerate(matches, start=1):
                rows_to_insert.append({
                    "video_id": video_id,
                    "video_name": video_name,
                    "frame_number": frame["frame_number"],
                    "video_time_seconds": frame["video_time_seconds"],
                    "video_time": frame["video_time"],
                    "frame_gcs_uri": uri,
                    "product_handle": match.product_handle,
                    "product_title": match.product_title,
                    "product_type": match.product_type,
                    "vendor": match.vendor,
                    "price": match.price,
                    "match_image_gcs_uri": match.image_gcs_uri,
                    "distance": round(match.distance, 4),
                    "match_rank": rank,
                })

        # Batch insert all rows
        bq_insert_time = 0.0
        if rows_to_insert:
            t0 = time.time()
            bq_errors = self._bq_client.insert_rows_json(
                self.full_table_id, rows_to_insert
            )
            bq_insert_time = round(time.time() - t0, 2)
            logger.info(f"  BQ insert: {bq_insert_time}s ({len(rows_to_insert)} rows)")
            if bq_errors:
                logger.error(f"BigQuery insert errors: {bq_errors}")

        timeline = self._build_timeline(rows_to_insert)

        frames_with_results = len(matches_by_uri)
        frames_without = len(frames) - frames_with_results

        return {
            "video_id": video_id,
            "video_name": video_name,
            "frames_processed": frames_with_results,
            "frames_errors": frames_without,
            "matches_saved": len(rows_to_insert),
            "errors": [],
            "timeline": timeline,
            "timing": {
                "bq_embedding_and_search_seconds": bq_query_time,
                "bq_insert_seconds": bq_insert_time,
            },
        }

    def _build_timeline(self, rows: list[dict]) -> list[dict]:
        """Build a timeline of unique products per video timestamp.

        Groups by frame, keeps only the #1 match per frame.
        If the best match distance exceeds the threshold, the frame
        is marked as 'Undefined Product'.
        """
        threshold = self._config.distance_threshold

        # Get rank-1 matches grouped by frame
        top_matches: dict[int, dict] = {}
        for row in rows:
            if row["match_rank"] == 1:
                top_matches[row["frame_number"]] = row

        # Build per-frame entries sorted by time
        timeline = []
        seen_products: set[str] = set()

        for frame_num in sorted(top_matches):
            row = top_matches[frame_num]

            if row["distance"] > threshold:
                handle = "undefined"
                title = "Undefined Product"
                price = "-"
            else:
                handle = row["product_handle"]
                title = row["product_title"]
                price = row["price"]

            is_new = handle not in seen_products
            seen_products.add(handle)

            timeline.append({
                "video_time": row["video_time"],
                "video_time_seconds": row["video_time_seconds"],
                "frame_number": frame_num,
                "product_handle": handle,
                "product_title": title,
                "price": price,
                "distance": row["distance"],
                "is_new_product": is_new,
            })

        return timeline

