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

import json
import os
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Config:
    project_id: str = os.environ.get("GCP_PROJECT_ID", "")
    location: str = os.environ.get("GCP_LOCATION", "us-central1")
    bq_dataset: str = os.environ.get("BQ_DATASET", "")
    bq_table: str = os.environ.get("BQ_TABLE", "product_embeddings")
    bucket_name: str = os.environ.get("GCS_BUCKET", "")
    video_frames_prefix: str = os.environ.get("GCS_PREFIX", "") + "/VideoFrames"
    frame_interval_seconds: int = int(os.environ.get("FRAME_INTERVAL_SECONDS", "30"))
    embedding_model_name: str = os.environ.get("EMBEDDING_MODEL", "multimodalembedding@001")
    gemini_model_name: str = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")
    distance_threshold: float = float(os.environ.get("DISTANCE_THRESHOLD", "0.5"))
    catalog_path: str = field(
        default_factory=lambda: os.environ.get(
            "CATALOG_PATH",
            os.path.join(os.path.dirname(os.path.abspath(__file__)), "products.json"),
        )
    )

    @property
    def bq_full_table(self) -> str:
        return f"{self.project_id}.{self.bq_dataset}.{self.bq_table}"

    def load_products(self) -> list[dict]:
        with open(self.catalog_path) as f:
            return json.load(f)["products"]
