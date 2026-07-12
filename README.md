# AMD Developer Hackathon ACT II - Track 2: Video Captioning Agent

A Dockerized video captioning agent that uses **Gemma-4-31B-it INT8** (lokeshe09/gemma-4-31B-it-INT8) running locally on AMD GPUs via ROCm to generate captions in four styles: **formal**, **sarcastic**, **humorous_tech**, and **humorous_non_tech**.

## Architecture

```
tasks.json -> download video -> extract keyframes (OpenCV) -> Gemma 4 31B INT8 (multimodal) -> 4 style captions -> results.json
```

### Pipeline
1. Reads `/input/tasks.json` containing video clip URLs
2. Downloads each video clip
3. Extracts 4-8 quality-scored keyframes using OpenCV (sharpness + contrast scoring)
4. Sends keyframes to Gemma-4-31B-it INT8 model with a structured prompt requesting 4 caption styles
5. Parses JSON output and writes `/output/results.json`

### Model
- **Model**: `lokeshe09/gemma-4-31B-it-INT8` (INT8 quantized Gemma 4 31B)
- **Quantization**: compressed-tensors INT8 (vision encoder, lm_head, embeddings, and norm layers in original precision)
- **VRAM**: ~33GB for model weights, ~38-42GB total with KV cache
- **Inference**: HuggingFace transformers with AutoModelForMultimodalLM

## I/O Format

**Input** (`/input/tasks.json`):
```json
[
  {
    "task_id": "v1",
    "video_url": "https://example.com/video.mp4",
    "styles": ["formal", "sarcastic", "humorous_tech", "humorous_non_tech"]
  }
]
```

**Output** (`/output/results.json`):
```json
[
  {
    "task_id": "v1",
    "captions": {
      "formal": "...",
      "sarcastic": "...",
      "humorous_tech": "...",
      "humorous_non_tech": "..."
    }
  }
]
```

## Docker

### Build
```bash
docker buildx build --platform linux/amd64 -t <your-registry>/amd-track2-video-captioning:latest --push .
```

### Run
```bash
docker run --rm \
  --device=/dev/kfd --device=/dev/dri \
  --group-add=video \
  --shm-size 16G \
  -v /path/to/tasks.json:/input/tasks.json:ro \
  -v /path/to/output:/output \
  <your-registry>/amd-track2-video-captioning:latest
```

## Configuration (Environment Variables)

| Variable | Default | Description |
|---|---|---|
| `MODEL_ID` | `lokeshe09/gemma-4-31B-it-INT8` | HuggingFace model ID |
| `HF_TOKEN` | (empty) | HuggingFace token for model download |
| `INPUT_PATH` | `/input/tasks.json` | Input tasks file |
| `OUTPUT_PATH` | `/output/results.json` | Output results file |
| `MAX_FRAMES` | `8` | Maximum keyframes to extract |
| `MAX_NEW_TOKENS` | `1024` | Max tokens to generate |
| `TEMPERATURE` | `1.0` | Sampling temperature |
| `PER_CLIP_TIMEOUT` | `300` | Per-clip timeout in seconds |

## Requirements Compliance

- Reads `/input/tasks.json`, writes `/output/results.json`
- linux/amd64 Docker manifest
- Image size under 10GB
- No hardcoded/cached answers
- Uses Gemma-4-31B-it INT8 model (eligible for Best Use of Gemma prize)
- Handles failures gracefully with fallback captions

## License
MIT
