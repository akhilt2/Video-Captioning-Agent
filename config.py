import os

INPUT_PATH = os.environ.get("INPUT_PATH", "/input/tasks.json")
OUTPUT_PATH = os.environ.get("OUTPUT_PATH", "/output/results.json")

MODEL_ID = os.environ.get("MODEL_ID", "lokeshe09/gemma-4-31B-it-INT8")
HF_TOKEN = os.environ.get("HF_TOKEN", os.environ.get("HUGGING_FACE_HUB_TOKEN", ""))

MAX_FRAMES = int(os.environ.get("MAX_FRAMES", "8"))
MIN_FRAMES = int(os.environ.get("MIN_FRAMES", "4"))
FRAME_JPEG_QUALITY = int(os.environ.get("FRAME_JPEG_QUALITY", "85"))
FRAME_MAX_SIZE = int(os.environ.get("FRAME_MAX_SIZE", "1024"))

MAX_NEW_TOKENS = int(os.environ.get("MAX_NEW_TOKENS", "1024"))
TEMPERATURE = float(os.environ.get("TEMPERATURE", "1.0"))
TOP_P = float(os.environ.get("TOP_P", "0.95"))
TOP_K = int(os.environ.get("TOP_K", "64"))

ENABLE_THINKING = os.environ.get("ENABLE_THINKING", "false").lower() == "true"
PER_CLIP_TIMEOUT = int(os.environ.get("PER_CLIP_TIMEOUT", "300"))
MAX_RETRIES = int(os.environ.get("MAX_RETRIES", "2"))

VIDEO_DOWNLOAD_TIMEOUT = int(os.environ.get("VIDEO_DOWNLOAD_TIMEOUT", "60"))
MAX_VIDEO_SIZE_MB = int(os.environ.get("MAX_VIDEO_SIZE_MB", "500"))

STYLES = ["formal", "sarcastic", "humorous_tech", "humorous_non_tech"]
