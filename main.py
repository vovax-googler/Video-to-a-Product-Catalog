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
import os
import subprocess
import time

import vertexai
from flask import Flask, jsonify, request, send_from_directory

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
logger = logging.getLogger(__name__)

from config import Config
from services import (
    ProductCatalog,
    ProductCompareService,
    ProductSearchService,
    VideoAnalyzerService,
    VideoFrameExtractor,
    ItemDetectorService,
)

# --- App & config initialization ---
app = Flask(__name__)
config = Config()

vertexai.init(project=config.project_id, location=config.location)

# --- Service instances ---
products = config.load_products()
catalog = ProductCatalog(products)
search_service = ProductSearchService(config)
compare_service = ProductCompareService(config, products)
video_extractor = VideoFrameExtractor(config)
video_analyzer = VideoAnalyzerService(config)
item_detector = ItemDetectorService(config)


# --- Routes ---


@app.route("/")
def hello_world():
    name = os.environ.get("NAME", "World")
    return f"Hello {name}!"


@app.route("/search", methods=["GET"])
def search_form():
    return """<!DOCTYPE html>
<html>
<head><title>Product Search</title></head>
<body>
  <h1>Product Image Search</h1>
  <form action="/search" method="post" enctype="multipart/form-data">
    <label for="image">Upload an image:</label><br><br>
    <input type="file" name="image" accept="image/*" required><br><br>
    <button type="submit">Search</button>
  </form>
</body>
</html>"""


@app.route("/search", methods=["POST"])
def search_products():
    if "image" not in request.files or not request.files["image"].filename:
        return jsonify({"error": "Provide an image file"}), 400

    try:
        image_bytes = request.files["image"].read()
        results, timing = search_service.search_by_image(image_bytes)
        return jsonify({"results": results, "timing": timing})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/catalog")
def catalog_page():
    return catalog.build_catalog_html()


@app.route("/compare", methods=["POST"])
def compare_products():
    if "image" not in request.files or not request.files["image"].filename:
        return jsonify({"error": "Provide an image file"}), 400

    try:
        image_bytes = request.files["image"].read()
        results = compare_service.compare(image_bytes)
        return jsonify({"results": results})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/extract-frames", methods=["GET"])
def extract_frames_form():
    return f"""<!DOCTYPE html>
<html>
<head><title>Video Frame Extractor</title></head>
<body>
  <h1>Video Frame Extractor</h1>
  <p>Upload a video file to extract frames every {config.frame_interval_seconds} seconds and save them to GCS.</p>
  <form action="/extract-frames" method="post" enctype="multipart/form-data">
    <label for="video">Upload a video:</label><br><br>
    <input type="file" name="video" accept="video/*" required><br><br>
    <label for="interval">Frame interval (seconds):</label>
    <input type="number" name="interval" value="{config.frame_interval_seconds}" min="1"><br><br>
    <button type="submit">Extract Frames</button>
  </form>
</body>
</html>"""


@app.route("/extract-frames", methods=["POST"])
def extract_frames():
    if "video" not in request.files or not request.files["video"].filename:
        return jsonify({"error": "Provide a video file"}), 400

    interval = int(request.form.get("interval", config.frame_interval_seconds))
    if interval < 1:
        return jsonify({"error": "Interval must be at least 1 second"}), 400

    try:
        result = video_extractor.extract_and_upload(request.files["video"], interval)
        return jsonify(result)
    except subprocess.CalledProcessError as e:
        return jsonify({"error": f"FFmpeg failed: {e.stderr}"}), 500
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/analyzer")
def analyzer_ui():
    return send_from_directory("static", "analyzer.html")


@app.route("/api/products")
def api_products():
    """Return product catalog with images for the frontend."""
    result = []
    for p in products:
        result.append({
            "handle": p["handle"],
            "title": p["title"],
            "price": p["variants"][0]["price"] if p.get("variants") else "0",
            "images": [{"src": img["src"]} for img in p.get("images", [])],
        })
    return jsonify({"products": result})


@app.route("/analyze-video", methods=["GET"])
def analyze_video_form():
    return f"""<!DOCTYPE html>
<html>
<head><title>Video Product Analyzer</title></head>
<body>
  <h1>Video Product Analyzer</h1>
  <p>Upload a video to extract frames every N seconds, search each frame against the product catalog,
     and save all matches to BigQuery for analysis.</p>
  <form action="/analyze-video" method="post" enctype="multipart/form-data">
    <label for="video">Upload a video:</label><br><br>
    <input type="file" name="video" accept="video/*" required><br><br>
    <label for="interval">Frame interval (seconds):</label>
    <input type="number" name="interval" value="{config.frame_interval_seconds}" min="1"><br><br>
    <label for="top_k">Top matches per frame:</label>
    <input type="number" name="top_k" value="5" min="1" max="20"><br><br>
    <button type="submit">Analyze Video</button>
  </form>
</body>
</html>"""


@app.route("/analyze-video", methods=["POST"])
def analyze_video():
    if "video" not in request.files or not request.files["video"].filename:
        return jsonify({"error": "Provide a video file"}), 400

    interval = int(request.form.get("interval", config.frame_interval_seconds))
    top_k = int(request.form.get("top_k", 5))

    if interval < 1:
        return jsonify({"error": "Interval must be at least 1 second"}), 400

    try:
        video_file = request.files["video"]
        video_name = video_file.filename
        total_start = time.time()

        # Step 1: Extract frames and upload to GCS
        t0 = time.time()
        extraction = video_extractor.extract_and_upload(video_file, interval)
        extraction_time = round(time.time() - t0, 2)
        logger.info(f"Frame extraction + GCS upload: {extraction_time}s ({extraction['frame_count']} frames)")

        # Step 2: Search each frame and save results to BQ
        video_id = extraction["folder"].rstrip("/").split("/")[-1]
        t0 = time.time()
        analysis = video_analyzer.analyze_video_frames(
            video_id=video_id,
            video_name=video_name,
            frames=extraction["frames"],
            top_k=top_k,
        )
        analysis_time = round(time.time() - t0, 2)
        logger.info(f"Frame analysis + BQ insert: {analysis_time}s ({analysis['frames_processed']} frames)")

        total_time = round(time.time() - total_start, 2)
        logger.info(f"Total analyze-video: {total_time}s")

        extraction_timing = extraction.get("timing", {})
        analysis_timing = analysis.get("timing", {})

        timing = {
            "extraction": {
                "total_seconds": extraction_time,
                "save_to_disk_seconds": extraction_timing.get("save_to_disk_seconds", 0),
                "ffmpeg_extraction_seconds": extraction_timing.get("ffmpeg_extraction_seconds", 0),
                "gcs_upload_seconds": extraction_timing.get("gcs_upload_seconds", 0),
            },
            "analysis": {
                "total_seconds": analysis_time,
                "bq_embedding_and_search_seconds": analysis_timing.get("bq_embedding_and_search_seconds", 0),
                "bq_insert_seconds": analysis_timing.get("bq_insert_seconds", 0),
            },
            "total_seconds": total_time,
        }

        return jsonify({
            "extraction": {
                "folder": extraction["folder"],
                "frame_count": extraction["frame_count"],
                "interval_seconds": extraction["interval_seconds"],
            },
            "analysis": analysis,
            "timing": timing,
        })

    except subprocess.CalledProcessError as e:
        return jsonify({"error": f"FFmpeg failed: {e.stderr}"}), 500
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/detect-items", methods=["POST"])
def detect_items():
    """Upload a video, extract frames, and detect items with bounding boxes."""
    if "video" not in request.files or not request.files["video"].filename:
        return jsonify({"error": "Provide a video file"}), 400

    interval = int(request.form.get("interval", config.frame_interval_seconds))
    if interval < 1:
        return jsonify({"error": "Interval must be at least 1 second"}), 400

    try:
        video_file = request.files["video"]
        total_start = time.time()

        # Step 1: Extract frames and upload to GCS
        t0 = time.time()
        extraction = video_extractor.extract_and_upload(video_file, interval)
        extraction_time = round(time.time() - t0, 2)
        logger.info(f"Frame extraction: {extraction_time}s ({extraction['frame_count']} frames)")

        # Step 2: Detect items via BQ Gemini, crop and upload
        video_id = extraction["folder"].rstrip("/").split("/")[-1]
        t0 = time.time()
        detection = item_detector.detect_items_in_frames(
            video_id=video_id,
            frames=extraction["frames"],
        )
        detection_time = round(time.time() - t0, 2)
        logger.info(f"Item detection: {detection_time}s ({detection['total_items_detected']} items)")

        total_time = round(time.time() - total_start, 2)

        detection_timing = detection.get("timing", {})

        return jsonify({
            "extraction": {
                "folder": extraction["folder"],
                "frame_count": extraction["frame_count"],
                "interval_seconds": extraction["interval_seconds"],
            },
            "detection": detection,
            "timing": {
                "extraction_seconds": extraction_time,
                "bq_detection_seconds": detection_timing.get("bq_detection_seconds", 0),
                "crop_upload_seconds": detection_timing.get("crop_upload_seconds", 0),
                "detection_total_seconds": detection_time,
                "total_seconds": total_time,
            },
        })

    except subprocess.CalledProcessError as e:
        return jsonify({"error": f"FFmpeg failed: {e.stderr}"}), 500
    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=int(os.environ.get("PORT", 3000)))
