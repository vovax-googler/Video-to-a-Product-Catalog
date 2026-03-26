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

from vertexai.generative_models import GenerativeModel, Part

from config import Config

COMPARE_PROMPT = (
    "Your goal is to see if both products in these images are the same. "
    "Compare the original product image with the product catalog image. "
    'Respond with ONLY a valid JSON object in the format: {"similarity": score} '
    "where score is between 0 and 100. "
    "100 means identical product, 0 means completely different."
)


class ProductCompareService:
    """Compares an uploaded image against catalog products using Gemini vision.

    WARNING: Strictly for testing/demo purposes only.
    Not suitable for production — makes a separate Gemini API call for each
    of the ~197 images sequentially, resulting in slow response times and
    high API costs. For production, use ProductSearchService instead.
    """

    def __init__(self, config: Config, products: list[dict]):
        self._model = GenerativeModel(config.gemini_model_name)
        self._products = products

    def compare(self, image_bytes: bytes) -> list[dict]:
        original_part = Part.from_data(data=image_bytes, mime_type="image/jpeg")
        results: list[dict] = []

        for product in self._products:
            handle = product["handle"]
            title = product["title"]
            price = (
                product["variants"][0]["price"]
                if product.get("variants")
                else "0"
            )

            for img in product.get("images", []):
                result = self._compare_single(
                    original_part, img["src"], handle, title, price
                )
                results.append(result)

        results.sort(key=lambda x: x["similarity"], reverse=True)
        return results

    def _compare_single(
        self,
        original_part: Part,
        product_image_url: str,
        handle: str,
        title: str,
        price: str,
    ) -> dict:
        base = {
            "product_id": handle,
            "name": title,
            "price": price,
            "image": product_image_url,
        }

        try:
            product_image_part = Part.from_uri(
                uri=product_image_url, mime_type="image/jpeg"
            )
            response = self._model.generate_content(
                [original_part, product_image_part, COMPARE_PROMPT],
                generation_config={"response_mime_type": "application/json"},
            )
            score_data = json.loads(response.text.strip())
            base["similarity"] = score_data.get("similarity", 0)
        except Exception as e:
            base["similarity"] = 0
            base["error"] = str(e)

        return base
