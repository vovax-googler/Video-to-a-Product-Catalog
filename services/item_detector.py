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

import io
import json
import logging
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

from google.cloud import bigquery, storage
from PIL import Image

from config import Config

logger = logging.getLogger(__name__)

BQ_FRAMES_OBJECT_TABLE = "video_frames"
BQ_GEMINI_MODEL = "gemini_flash"

ITEM_DETECTION_PROMPT = """Analyze this image and detect the 1-2 fashion/clothing items that are the absolute clear focus of the image (specifically, items being held up to the camera or prominently worn by the main person in the foreground).

Strict Rules:
- Ignore all background items (do not detect the mannequin, items on tables, or clothing racks).
- Focus on accuracy over quantity. Only return 1 or 2 items maximum.
- Be highly specific with the "name" by including the exact primary colors and visible patterns (do not guess colors).

Output Format:
Return a JSON array. Each item should have:
- "name": A highly descriptive name of the item (e.g., "Blue and White Tie-Dye Sweatpants", "Solid Bright Orange T-shirt").
- "box_2d": The bounding box as [ymin, xmin, ymax, xmax] with coordinates normalized to 0-1000. Ensure the box tightly surrounds the visible portion of the item.

Example response format:
[
  {"name": "Blue and White Tie-Dye Sweatpants", "box_2d": [250, 0, 980, 890]}
]"""


class ItemDetectorService:
    """Detects items in video frames using Gemini via BigQuery, then crops and uploads."""

    def __init__(self, config: Config):
        self._config = config
        self._bq_client = bigquery.Client(project=config.project_id)
        self._storage_client = storage.Client(project=config.project_id)

    def detect_items_in_frames(
        self,
        video_id: str,
        frames: list[dict],
    ) -> dict:
        """Detect items in all frames via BQ ML.GENERATE_TEXT, then crop and upload.

        Args:
            video_id: Unique video analysis run ID (used for GCS folder).
            frames: List of frame dicts with url, frame_number, video_time, etc.

        Returns:
            Summary dict with all detected items and uploaded crop URIs.
        """
        frame_lookup = {f["url"]: f for f in frames}
        gcs_folder = frames[0]["url"].rsplit("/", 1)[0]
        gcs_prefix = f"{self._config.video_frames_prefix}/{video_id}/items"

        # Step 1: Run Gemini via BQ on all frames at once
        t0 = time.time()
        bq_rows = self._run_bq_detection(gcs_folder)
        bq_time = round(time.time() - t0, 2)
        logger.info(f"  BQ ML.GENERATE_TEXT: {bq_time}s ({len(bq_rows)} rows)")

        # Step 2: Parse results and crop items in parallel
        t0 = time.time()
        all_results = []
        errors = []

        def process_row(row):
            uri = row["uri"]
            frame = frame_lookup.get(uri)
            if not frame:
                logger.warning(f"  Unknown frame URI in BQ results: {uri}")
                return None

            frame_num = frame["frame_number"]
            video_time = frame["video_time"]
            video_time_seconds = frame["video_time_seconds"]

            items = self._parse_items(row["result"])
            if not items:
                return {
                    "frame_number": frame_num,
                    "video_time": video_time,
                    "video_time_seconds": video_time_seconds,
                    "items": [],
                }

            # Download frame, crop items, upload crops
            image_bytes = self._download_from_gcs(uri)
            img = Image.open(io.BytesIO(image_bytes))
            width, height = img.size

            uploaded_items = []
            for i, item in enumerate(items):
                name = item.get("name", f"item_{i+1}")
                box = item.get("box_2d", [])
                if len(box) < 4:
                    continue

                ymin, xmin, ymax, xmax = box[:4]
                ymin, ymax = sorted((ymin, ymax))
                xmin, xmax = sorted((xmin, xmax))

                left = (xmin / 1000) * width
                top = (ymin / 1000) * height
                right = (xmax / 1000) * width
                bottom = (ymax / 1000) * height

                cropped = img.crop((left, top, right, bottom))
                safe_name = name.replace(" ", "_").replace("/", "-")[:50]
                crop_filename = f"frame_{frame_num:03d}_{video_time}_{safe_name}.jpg"
                crop_gcs_uri = self._upload_image(
                    cropped, f"{gcs_prefix}/crops/{crop_filename}"
                )

                uploaded_items.append({
                    "name": name,
                    "box_2d": [ymin, xmin, ymax, xmax],
                    "crop_gcs_uri": crop_gcs_uri,
                })

            return {
                "frame_number": frame_num,
                "video_time": video_time,
                "video_time_seconds": video_time_seconds,
                "items": uploaded_items,
            }

        with ThreadPoolExecutor(max_workers=8) as executor:
            futures = {executor.submit(process_row, row): row for row in bq_rows}
            for future in as_completed(futures):
                try:
                    result = future.result()
                    if result is not None:
                        all_results.append(result)
                except Exception as e:
                    row = futures[future]
                    logger.error(f"  Crop/upload failed for {row['uri']}: {e}")
                    errors.append({"uri": row["uri"], "error": str(e)})

        all_results.sort(key=lambda r: r["frame_number"])
        crop_time = round(time.time() - t0, 2)
        total_items = sum(len(r["items"]) for r in all_results)
        logger.info(f"  Crop + upload: {crop_time}s, {total_items} items across {len(all_results)} frames")

        return {
            "video_id": video_id,
            "frames_processed": len(all_results),
            "frames_errors": len(errors),
            "total_items_detected": total_items,
            "frame_results": all_results,
            "errors": errors,
            "timing": {
                "bq_detection_seconds": bq_time,
                "crop_upload_seconds": crop_time,
            },
        }

    def _run_bq_detection(self, gcs_folder: str) -> list[dict]:
        """Run ML.GENERATE_TEXT on frames in the object table."""
        dataset = f"{self._config.project_id}.{self._config.bq_dataset}"
        object_table = f"{dataset}.{BQ_FRAMES_OBJECT_TABLE}"
        gemini_model = f"{dataset}.{BQ_GEMINI_MODEL}"

        query = f"""
            SELECT
                uri,
                ml_generate_text_llm_result AS result
            FROM ML.GENERATE_TEXT(
                MODEL `{gemini_model}`,
                (
                    SELECT *, @prompt AS prompt
                    FROM `{object_table}`
                    WHERE uri LIKE @gcs_pattern
                ),
                STRUCT(TRUE AS flatten_json_output)
            )
        """

        job_config = bigquery.QueryJobConfig(
            query_parameters=[
                bigquery.ScalarQueryParameter("prompt", "STRING", ITEM_DETECTION_PROMPT),
                bigquery.ScalarQueryParameter("gcs_pattern", "STRING", f"{gcs_folder}/%"),
            ]
        )

        logger.info(f"  Running BQ item detection for frames in {gcs_folder}/...")
        rows = list(self._bq_client.query(query, job_config=job_config).result())
        return [{"uri": row.uri, "result": row.result} for row in rows]

    def _parse_items(self, llm_result: str) -> list[dict]:
        """Parse Gemini response text into a list of item dicts."""
        if not llm_result:
            return []

        cleaned = llm_result.strip()
        if cleaned.startswith("```json"):
            cleaned = cleaned.replace("```json", "").replace("```", "")
        elif cleaned.startswith("```"):
            cleaned = cleaned.replace("```", "")
        cleaned = cleaned.strip()

        try:
            parsed = json.loads(cleaned)
        except json.JSONDecodeError:
            logger.warning(f"  Failed to parse Gemini response: {cleaned[:200]}")
            return []

        if isinstance(parsed, dict) and "items" in parsed:
            parsed = parsed["items"]
        if not isinstance(parsed, list):
            parsed = [parsed]

        return parsed[:2]

    def _download_from_gcs(self, gcs_uri: str) -> bytes:
        path = gcs_uri.replace("gs://", "")
        bucket_name, blob_path = path.split("/", 1)
        bucket = self._storage_client.bucket(bucket_name)
        blob = bucket.blob(blob_path)
        return blob.download_as_bytes()

    def _upload_image(self, img: Image.Image, gcs_path: str) -> str:
        """Upload a PIL Image to GCS and return the gs:// URI."""
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=90)
        buf.seek(0)

        bucket = self._storage_client.bucket(self._config.bucket_name)
        blob = bucket.blob(gcs_path)
        blob.upload_from_file(buf, content_type="image/jpeg")

        return f"gs://{self._config.bucket_name}/{gcs_path}"
