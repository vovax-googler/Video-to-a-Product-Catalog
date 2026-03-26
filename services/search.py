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

import time

from google.cloud import bigquery
from vertexai.vision_models import Image, MultiModalEmbeddingModel

from config import Config


class ProductSearchService:
    """Searches for similar products using Vertex AI embeddings + BigQuery vector search."""

    def __init__(self, config: Config):
        self._config = config
        self._embedding_model = MultiModalEmbeddingModel.from_pretrained(
            config.embedding_model_name
        )
        self._bq_client = bigquery.Client(project=config.project_id)

    def search_by_image(self, image_bytes: bytes, top_k: int = 10) -> tuple[list[dict], dict]:
        t0 = time.time()
        query_image = Image(image_bytes=image_bytes)
        emb_response = self._embedding_model.get_embeddings(image=query_image)
        query_embedding = emb_response.image_embedding
        embedding_time = round(time.time() - t0, 3)

        embedding_str = ", ".join(str(v) for v in query_embedding)
        query = f"""
            SELECT
                base.product_handle,
                base.product_title,
                base.product_type,
                base.vendor,
                base.price,
                base.image_gcs_uri,
                distance
            FROM VECTOR_SEARCH(
                TABLE `{self._config.bq_full_table}`,
                'embedding',
                (SELECT [{embedding_str}] AS embedding),
                top_k => {top_k},
                distance_type => 'COSINE'
            )
            ORDER BY distance
        """

        t0 = time.time()
        results = []
        for row in self._bq_client.query(query).result():
            results.append({
                "product_id": row.product_handle,
                "name": row.product_title,
                "product_type": row.product_type,
                "vendor": row.vendor,
                "price": row.price,
                "image": row.image_gcs_uri,
                "distance": round(row.distance, 4),
            })
        bq_search_time = round(time.time() - t0, 3)

        timing = {
            "embedding_seconds": embedding_time,
            "bq_vector_search_seconds": bq_search_time,
        }
        return results, timing
