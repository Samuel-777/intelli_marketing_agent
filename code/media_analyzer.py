"""Local image/video metadata inspection without ungrounded semantic claims."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
from PIL import Image, UnidentifiedImageError


class MediaAnalyzer:
    """Inspect referenced local assets and sample video frames in temporary storage."""

    def __init__(self, dataset_root: str, vision_client: Optional[Any] = None):
        self.dataset_root = Path(dataset_root).resolve()
        self.vision_client = vision_client
        self._cache: Dict[str, Dict[str, Any]] = {}

    def analyze_ad(self, ad: Dict[str, Any]) -> Dict[str, Any]:
        """Return basic file metadata and optional model observations for one ad."""
        media_path = str(ad.get("media_path") or "").strip()
        if not media_path:
            return {"status": "not_attached", "semantic_analysis": "not_run"}
        if media_path in self._cache:
            return dict(self._cache[media_path])

        asset_path = (self.dataset_root / media_path).resolve()
        try:
            asset_path.relative_to(self.dataset_root)
        except ValueError:
            return {
                "status": "invalid_path",
                "semantic_analysis": "not_run",
                "detail": "Asset path escapes the dataset directory.",
            }
        if not asset_path.is_file():
            return {
                "status": "missing",
                "semantic_analysis": "not_run",
                "detail": f"Referenced media asset is missing: {media_path}",
            }

        suffix = asset_path.suffix.lower()
        if suffix in {".jpg", ".jpeg", ".png", ".webp", ".bmp"}:
            result = self._inspect_image(asset_path, media_path)
        elif suffix in {".mp4", ".mov", ".avi", ".mkv"}:
            result = self._inspect_video(asset_path, media_path)
        else:
            result = {
                "status": "unsupported_format",
                "media_path": media_path,
                "semantic_analysis": "not_run",
            }
        self._cache[media_path] = result
        return dict(result)

    def _inspect_image(self, path: Path, relative_path: str) -> Dict[str, Any]:
        try:
            with Image.open(path) as image:
                image.verify()
            with Image.open(path) as image:
                result: Dict[str, Any] = {
                    "status": "readable",
                    "media_path": relative_path,
                    "media_type": "image",
                    "format": image.format,
                    "width": image.width,
                    "height": image.height,
                    "mode": image.mode,
                    "file_size_bytes": path.stat().st_size,
                    "semantic_analysis": "not_run",
                }
                if self.vision_client is not None:
                    result["semantic_analysis"] = "completed"
                    result["observations"] = self.vision_client.analyze_images(
                        [path], context=f"Advertisement {relative_path}"
                    )
                return result
        except (OSError, UnidentifiedImageError, ValueError) as error:
            return {
                "status": "unreadable",
                "media_path": relative_path,
                "media_type": "image",
                "semantic_analysis": "not_run",
                "detail": str(error),
            }

    def _inspect_video(self, path: Path, relative_path: str) -> Dict[str, Any]:
        capture = cv2.VideoCapture(str(path))
        if not capture.isOpened():
            capture.release()
            return {
                "status": "unreadable",
                "media_path": relative_path,
                "media_type": "video",
                "semantic_analysis": "not_run",
                "detail": "OpenCV could not open the video.",
            }
        fps = float(capture.get(cv2.CAP_PROP_FPS) or 0)
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        duration = frame_count / fps if fps > 0 else None
        sample_frames: List[Dict[str, Any]] = []
        image_paths: List[Path] = []
        try:
            with tempfile.TemporaryDirectory(prefix="campaign_media_frames_") as folder:
                if frame_count > 0:
                    positions = sorted({0, max(0, frame_count // 2), max(0, frame_count - 1)})
                    for frame_index in positions:
                        capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
                        ok, frame = capture.read()
                        if not ok or frame is None:
                            continue
                        frame_path = Path(folder) / f"frame_{frame_index}.jpg"
                        if cv2.imwrite(str(frame_path), frame):
                            image_paths.append(frame_path)
                            sample_frames.append({
                                "frame_index": frame_index,
                                "timestamp_seconds": (
                                    frame_index / fps if fps > 0 else None
                                ),
                                "width": int(frame.shape[1]),
                                "height": int(frame.shape[0]),
                            })
                semantic = "not_run"
                observations: List[str] = []
                if self.vision_client is not None and image_paths:
                    semantic = "completed"
                    observations = self.vision_client.analyze_images(
                        image_paths,
                        context=f"Representative frames from {relative_path}",
                    )
                result: Dict[str, Any] = {
                    "status": "readable" if sample_frames else "unreadable",
                    "media_path": relative_path,
                    "media_type": "video",
                    "width": width,
                    "height": height,
                    "fps": fps or None,
                    "frame_count": frame_count,
                    "duration_seconds": duration,
                    "sampled_frames": sample_frames,
                    "semantic_analysis": semantic,
                    "file_size_bytes": path.stat().st_size,
                }
                if observations:
                    result["observations"] = observations
                return result
        finally:
            capture.release()
