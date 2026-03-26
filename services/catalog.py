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


class ProductCatalog:
    """Provides read access to the product catalog."""

    def __init__(self, products: list[dict]):
        self._products = products

    @property
    def products(self) -> list[dict]:
        return self._products

    @property
    def total_images(self) -> int:
        return sum(len(p.get("images", [])) for p in self._products)

    @property
    def total_products(self) -> int:
        return len(self._products)

    def build_catalog_html(self) -> str:
        images_html = ""
        for product in self._products:
            for img in product.get("images", []):
                price = (
                    product["variants"][0]["price"]
                    if product.get("variants")
                    else "0"
                )
                images_html += (
                    '<div style="text-align:center">'
                    f'<img src="{img["src"]}" '
                    'style="width:100%;height:200px;object-fit:cover;border-radius:4px">'
                    '<div style="font-size:12px;margin-top:4px;overflow:hidden;'
                    f'white-space:nowrap;text-overflow:ellipsis">{product["title"]}</div>'
                    f'<div style="font-size:11px;color:#666">${price}</div>'
                    "</div>"
                )

        return f"""<!DOCTYPE html>
<html>
<head>
  <title>Product Catalog</title>
  <style>
    body {{ font-family: Arial, sans-serif; margin: 20px; }}
    h1 {{ margin-bottom: 20px; }}
    .grid {{ display: grid; grid-template-columns: repeat(5, 1fr); gap: 15px; }}
    .info {{ font-size: 13px; color: #888; margin-bottom: 15px; }}
  </style>
</head>
<body>
  <h1>Product Catalog</h1>
  <div class="info">{self.total_images} images from {self.total_products} products</div>
  <div class="grid">{images_html}</div>
</body>
</html>"""
