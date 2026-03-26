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
import re
import shutil
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime

import imageio_ffmpeg
from google.cloud import storage

logger = logging.getLogger(__name__)

from config import Config


class VideoFrameExtractor:
    """Extracts frames from a video file and uploads them to GCS."""

    def __init__(self, config: Config):
        self._config = config
        self._storage_client = storage.Client(project=config.project_id)
        self._ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()

    def extract_and_upload(
        self, video_file, interval: int | None = None
    ) -> dict:
        """Extract frames from a video and upload to GCS.

        Args:
            video_file: A file-like object (e.g. from Flask request.files).
            interval: Seconds between each extracted frame.

        Returns:
            Dict with folder path, frame count, interval, and frame details.
        """
        if interval is None:
            interval = self._config.frame_interval_seconds

        folder_name = self._build_folder_name(video_file.filename)
        gcs_folder = f"{self._config.video_frames_prefix}/{folder_name}"

        temp_dir = tempfile.mkdtemp(prefix="video_frames_")
        try:
            t0 = time.time()
            local_video_path = self._save_video(video_file, temp_dir)
            save_time = round(time.time() - t0, 2)
            logger.info(f"  Video saved to disk: {save_time}s")

            t0 = time.time()
            frame_paths = self._extract_frames(local_video_path, temp_dir, interval)
            ffmpeg_time = round(time.time() - t0, 2)
            logger.info(f"  FFmpeg frame extraction: {ffmpeg_time}s ({len(frame_paths)} frames)")

            t0 = time.time()
            frames = self._upload_frames(frame_paths, gcs_folder, interval)
            upload_time = round(time.time() - t0, 2)
            logger.info(f"  GCS upload: {upload_time}s ({len(frames)} frames)")

            return {
                "folder": f"gs://{self._config.bucket_name}/{gcs_folder}/",
                "frame_count": len(frames),
                "interval_seconds": interval,
                "frames": frames,
                "timing": {
                    "save_to_disk_seconds": save_time,
                    "ffmpeg_extraction_seconds": ffmpeg_time,
                    "gcs_upload_seconds": upload_time,
                },
            }
        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)

    @staticmethod
    def _build_folder_name(filename: str) -> str:
        name = os.path.splitext(filename)[0]
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        return f"{name}_{timestamp}"

    @staticmethod
    def _save_video(video_file, temp_dir: str) -> str:
        ext = os.path.splitext(video_file.filename)[1] or ".mp4"
        path = os.path.join(temp_dir, f"input{ext}")
        video_file.save(path)
        return path

    def _get_video_duration(self, video_path: str) -> float:
        """Get video duration in seconds using ffmpeg."""
        result = subprocess.run(
            [self._ffmpeg_exe, "-nostdin", "-i", video_path],
            capture_output=True, text=True,
        )
        match = re.search(r"Duration:\s*(\d+):(\d+):(\d+)\.(\d+)", result.stderr)
        if match:
            h, m, s, cs = match.groups()
            return int(h) * 3600 + int(m) * 60 + int(s) + int(cs) / 100
        raise RuntimeError("Could not determine video duration")

    def _extract_single_frame(self, video_path: str, timestamp: float, output_path: str) -> str:
        """Extract a single frame at a specific timestamp using fast seeking."""
        command = [
            self._ffmpeg_exe,
            "-nostdin",
            "-y",
            "-ss", str(timestamp),
            "-i", video_path,
            "-frames:v", "1",
            "-q:v", "2",
            output_path,
        ]
        subprocess.run(command, capture_output=True, text=True, check=True)
        return output_path

    def _extract_frames(
        self, video_path: str, temp_dir: str, interval: int
    ) -> list[str]:
        frames_dir = os.path.join(temp_dir, "frames")
        os.makedirs(frames_dir, exist_ok=True)

        duration = self._get_video_duration(video_path)
        timestamps = []
        t = 0.0
        frame_num = 1
        while t < duration:
            timestamps.append((frame_num, t))
            t += interval
            frame_num += 1

        frame_paths = []

        def extract_one(args):
            fnum, ts = args
            out_path = os.path.join(frames_dir, f"frame_{fnum:06d}.jpg")
            self._extract_single_frame(video_path, ts, out_path)
            return out_path

        with ThreadPoolExecutor(max_workers=8) as executor:
            futures = {executor.submit(extract_one, a): a for a in timestamps}
            for future in as_completed(futures):
                frame_paths.append(future.result())

        frame_paths.sort()
        return frame_paths

    @staticmethod
    def _frame_number(frame_path: str) -> int:
        """Extract the 1-based frame number from a filename like frame_000003.jpg."""
        match = re.search(r"frame_(\d+)", os.path.basename(frame_path))
        return int(match.group(1)) if match else 0

    @staticmethod
    def _format_timestamp(total_seconds: int) -> str:
        """Format seconds into HH:MM:SS."""
        h, remainder = divmod(total_seconds, 3600)
        m, s = divmod(remainder, 60)
        return f"{h:02d}:{m:02d}:{s:02d}"

    def _upload_frames(
        self, frame_paths: list[str], gcs_folder: str, interval: int
    ) -> list[dict]:
        bucket = self._storage_client.bucket(self._config.bucket_name)
        results: list[dict] = []

        def upload_single(frame_path: str) -> dict:
            frame_filename = os.path.basename(frame_path)
            blob_path = f"{gcs_folder}/{frame_filename}"
            blob = bucket.blob(blob_path)
            blob.upload_from_filename(frame_path)

            frame_num = self._frame_number(frame_path)
            time_seconds = (frame_num - 1) * interval

            return {
                "url": f"gs://{self._config.bucket_name}/{blob_path}",
                "frame_number": frame_num,
                "video_time_seconds": time_seconds,
                "video_time": self._format_timestamp(time_seconds),
            }

        with ThreadPoolExecutor(max_workers=16) as executor:
            futures = {executor.submit(upload_single, fp): fp for fp in frame_paths}
            for future in as_completed(futures):
                results.append(future.result())

        results.sort(key=lambda x: x["frame_number"])
        return results
