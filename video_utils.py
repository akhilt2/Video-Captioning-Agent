import io
import os
import tempfile
import logging

import cv2
import numpy as np
from PIL import Image

import config

logger = logging.getLogger(__name__)


def download_video(url, timeout=None):
    if timeout is None:
        timeout = config.VIDEO_DOWNLOAD_TIMEOUT
    import httpx
    max_bytes = config.MAX_VIDEO_SIZE_MB * 1024 * 1024
    tmp_fd, tmp_path = tempfile.mkstemp(suffix=".mp4")
    os.close(tmp_fd)
    try:
        with httpx.Client(timeout=timeout, follow_redirects=True) as client:
            with client.stream("GET", url) as resp:
                resp.raise_for_status()
                total = 0
                with open(tmp_path, "wb") as f:
                    for chunk in resp.iter_bytes(chunk_size=1024 * 256):
                        total += len(chunk)
                        if total > max_bytes:
                            raise ValueError(
                                f"Video exceeds max size {config.MAX_VIDEO_SIZE_MB}MB"
                            )
                        f.write(chunk)
        logger.info("Downloaded %s (%.1f MB)", url, total / 1048576)
        return tmp_path
    except Exception:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
        raise


def _frame_quality(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    contrast = float(gray.std())
    return sharpness + 0.5 * contrast


def extract_keyframes(video_path, max_frames=None, min_frames=None):
    if max_frames is None:
        max_frames = config.MAX_FRAMES
    if min_frames is None:
        min_frames = config.MIN_FRAMES

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = total_frames / fps if fps > 0 else 0
    logger.info("Video: %.1fs, %d frames, %.1f fps", duration, total_frames, fps)

    if fps <= 0:
        fps = 25.0
    sample_interval = max(1, int(fps))
    if duration > 60:
        sample_interval = max(1, int(total_frames / max_frames))

    frames_with_scores = []
    idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if idx % sample_interval == 0:
            score = _frame_quality(frame)
            frames_with_scores.append((score, idx, frame))
        idx += 1
    cap.release()

    if len(frames_with_scores) < min_frames:
        cap = cv2.VideoCapture(video_path)
        frames_with_scores = []
        idx = 0
        step = max(1, total_frames // max_frames)
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if idx % step == 0:
                score = _frame_quality(frame)
                frames_with_scores.append((score, idx, frame))
            idx += 1
        cap.release()

    frames_with_scores.sort(key=lambda x: -x[0])
    selected = frames_with_scores[:max_frames]
    selected.sort(key=lambda x: x[1])

    images = []
    for _, _, frame in selected:
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w = frame_rgb.shape[:2]
        if max(h, w) > config.FRAME_MAX_SIZE:
            scale = config.FRAME_MAX_SIZE / max(h, w)
            frame_rgb = cv2.resize(
                frame_rgb, (int(w * scale), int(h * scale)),
                interpolation=cv2.INTER_AREA,
            )
        images.append(Image.fromarray(frame_rgb))

    logger.info("Extracted %d keyframes from %d candidates", len(images), len(frames_with_scores))
    return images
