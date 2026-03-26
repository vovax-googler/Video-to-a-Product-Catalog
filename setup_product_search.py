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

"""
One-time setup script to ingest products into BigQuery
with Vertex AI multimodal embeddings for image search.

Usage:
    python setup_product_search.py

Requires env vars:
    GCP_PROJECT_ID  - Google Cloud project ID
    GCS_BUCKET      - GCS bucket name
    GCS_PREFIX      - GCS path prefix (e.g. "my_project")
    BQ_DATASET      - BigQuery dataset name
"""

import json
import logging
import os

import requests as req_lib
import vertexai
from google.cloud import bigquery, storage
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from vertexai.vision_models import Image, MultiModalEmbeddingModel

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
)
log = logging.getLogger(__name__)

PROJECT_ID = os.environ.get("GCP_PROJECT_ID", "")
LOCATION = os.environ.get("GCP_LOCATION", "us-central1")
BUCKET_NAME = os.environ.get("GCS_BUCKET", "")
GCS_PREFIX = os.environ.get("GCS_PREFIX", "")

BQ_DATASET = os.environ.get("BQ_DATASET", "")
BQ_TABLE = "product_embeddings"
BQ_FULL_TABLE = f"{PROJECT_ID}.{BQ_DATASET}.{BQ_TABLE}"


def make_http_session():
    session = req_lib.Session()
    retry = Retry(total=3, backoff_factor=1, status_forcelist=[429, 500, 502, 503, 504])
    adapter = HTTPAdapter(max_retries=retry)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session


def upload_images_to_gcs(products, storage_client, http_session):
    """Download images from Shopify CDN and upload to GCS."""
    bucket = storage_client.bucket(BUCKET_NAME)
    uploaded = 0
    skipped = 0

    for product in products:
        handle = product["handle"]
        for img in product.get("images", []):
            image_id = img["id"]
            blob_path = f"{GCS_PREFIX}/images/{handle}/{image_id}.jpg" if GCS_PREFIX else f"images/{handle}/{image_id}.jpg"
            blob = bucket.blob(blob_path)

            if blob.exists():
                skipped += 1
                continue

            try:
                resp = http_session.get(img["src"], timeout=30)
                resp.raise_for_status()
                blob.upload_from_string(resp.content, content_type="image/jpeg")
                uploaded += 1
                if uploaded % 20 == 0:
                    log.info("Uploaded %d images so far...", uploaded)
            except Exception:
                log.exception("Failed to upload image %s for %s", image_id, handle)

    log.info("Images: %d uploaded, %d skipped (already existed)", uploaded, skipped)


def create_bq_table(bq_client):
    """Create BigQuery dataset and table for embeddings."""
    dataset_ref = bigquery.DatasetReference(PROJECT_ID, BQ_DATASET)
    try:
        bq_client.get_dataset(dataset_ref)
        log.info("Dataset %s already exists.", BQ_DATASET)
    except Exception:
        dataset = bigquery.Dataset(dataset_ref)
        dataset.location = "US"
        bq_client.create_dataset(dataset)
        log.info("Created dataset %s.", BQ_DATASET)

    schema = [
        bigquery.SchemaField("image_id", "STRING"),
        bigquery.SchemaField("product_handle", "STRING"),
        bigquery.SchemaField("product_title", "STRING"),
        bigquery.SchemaField("product_type", "STRING"),
        bigquery.SchemaField("vendor", "STRING"),
        bigquery.SchemaField("price", "STRING"),
        bigquery.SchemaField("image_gcs_uri", "STRING"),
        bigquery.SchemaField("embedding", "FLOAT64", mode="REPEATED"),
    ]

    table_ref = dataset_ref.table(BQ_TABLE)
    try:
        bq_client.get_table(table_ref)
        log.info("Table %s already exists.", BQ_FULL_TABLE)
    except Exception:
        table = bigquery.Table(table_ref, schema=schema)
        bq_client.create_table(table)
        log.info("Created table %s.", BQ_FULL_TABLE)


def get_existing_image_ids(bq_client):
    """Get set of image_ids already in BQ table."""
    query = f"SELECT image_id FROM `{BQ_FULL_TABLE}`"
    try:
        result = bq_client.query(query).result()
        return {row.image_id for row in result}
    except Exception:
        return set()


def generate_embeddings_and_insert(products, bq_client, embedding_model):
    """Generate embeddings for each product image and insert into BQ."""
    existing_ids = get_existing_image_ids(bq_client)
    log.info("Found %d existing embeddings in BQ.", len(existing_ids))

    rows_to_insert = []
    processed = 0
    skipped = 0

    for product in products:
        handle = product["handle"]
        title = product["title"]
        product_type = product.get("product_type", "Apparel")
        vendor = product.get("vendor", "")
        price = product["variants"][0]["price"] if product.get("variants") else "0"

        for img in product.get("images", []):
            image_id = str(img["id"])

            if image_id in existing_ids:
                skipped += 1
                continue

            blob_path = f"{GCS_PREFIX}/images/{handle}/{image_id}.jpg" if GCS_PREFIX else f"images/{handle}/{image_id}.jpg"
            gcs_uri = f"gs://{BUCKET_NAME}/{blob_path}"

            try:
                gcs_image = Image.load_from_file(gcs_uri)
                emb_response = embedding_model.get_embeddings(image=gcs_image)
                embedding = emb_response.image_embedding

                rows_to_insert.append({
                    "image_id": image_id,
                    "product_handle": handle,
                    "product_title": title,
                    "product_type": product_type,
                    "vendor": vendor,
                    "price": str(price),
                    "image_gcs_uri": gcs_uri,
                    "embedding": embedding,
                })
                processed += 1

                if processed % 10 == 0:
                    log.info("Generated %d embeddings so far...", processed)

                # Insert in batches of 50
                if len(rows_to_insert) >= 50:
                    errors = bq_client.insert_rows_json(BQ_FULL_TABLE, rows_to_insert)
                    if errors:
                        log.error("BQ insert errors: %s", errors)
                    rows_to_insert = []

            except Exception:
                log.exception("Failed to embed image %s for %s", image_id, handle)

    # Insert remaining rows
    if rows_to_insert:
        errors = bq_client.insert_rows_json(BQ_FULL_TABLE, rows_to_insert)
        if errors:
            log.error("BQ insert errors: %s", errors)

    log.info("Embeddings: %d generated, %d skipped (already existed)", processed, skipped)


def verify(bq_client):
    """Count rows in the BQ table."""
    query = f"SELECT COUNT(*) as cnt, COUNT(DISTINCT product_handle) as products FROM `{BQ_FULL_TABLE}`"
    result = list(bq_client.query(query).result())
    row = result[0]
    log.info("BQ table: %d rows, %d unique products", row.cnt, row.products)


def main():
    catalog_path = os.environ.get("CATALOG_PATH", "products.json")
    log.info(f"Loading products from {catalog_path}...")
    with open(catalog_path) as f:
        data = json.load(f)
    products = data["products"]
    total_images = sum(len(p.get("images", [])) for p in products)
    log.info("Loaded %d products with %d images", len(products), total_images)

    # Step 1: Upload images to GCS
    log.info("--- Step 1: Upload images to GCS ---")
    storage_client = storage.Client(project=PROJECT_ID)
    http_session = make_http_session()
    upload_images_to_gcs(products, storage_client, http_session)

    # Step 2: Create BQ table
    log.info("--- Step 2: Create BigQuery table ---")
    bq_client = bigquery.Client(project=PROJECT_ID)
    create_bq_table(bq_client)

    # Step 3: Generate embeddings and insert
    log.info("--- Step 3: Generate embeddings & insert into BQ ---")
    vertexai.init(project=PROJECT_ID, location=LOCATION)
    embedding_model = MultiModalEmbeddingModel.from_pretrained("multimodalembedding@001")
    generate_embeddings_and_insert(products, bq_client, embedding_model)

    # Step 4: Verify
    log.info("--- Step 4: Verify ---")
    verify(bq_client)

    log.info("Setup complete! You can now use /search endpoint.")


if __name__ == "__main__":
    main()
