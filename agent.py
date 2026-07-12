#!/usr/bin/env python3
import json
import os
import sys
import logging
import signal
import time
import traceback

import torch
import config
from video_utils import download_video, extract_keyframes
from model_utils import generate_captions, load_model, get_device

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("agent")

FALLBACK_CAPTIONS = {
    "formal": "A video clip showing activity in a recorded scene.",
    "sarcastic": "Oh look, another video. How thrilling.",
    "humorous_tech": "This video is like my code - it runs but nobody knows why.",
    "humorous_non_tech": "And this is why we can't have nice things.",
}


def _process_single_task(task):
    task_id = task.get("task_id", "unknown")
    video_url = task.get("video_url", "")
    styles = task.get("styles", config.STYLES)

    if not video_url:
        logger.error("No video_url for task %s", task_id)
        return {
            "task_id": task_id,
            "captions": {s: FALLBACK_CAPTIONS.get(s, "") for s in styles},
        }

    video_path = None
    try:
        logger.info("Processing task %s: %s", task_id, video_url)
        video_path = download_video(video_url)
        frames = extract_keyframes(video_path)

        if not frames:
            logger.error("No frames extracted for task %s", task_id)
            return {
                "task_id": task_id,
                "captions": {s: FALLBACK_CAPTIONS.get(s, "") for s in styles},
            }

        captions = generate_captions(frames)

        result_captions = {}
        for s in styles:
            mapped = s.replace("-", "_") if "-" in s else s
            result_captions[s] = captions.get(mapped, FALLBACK_CAPTIONS.get(s, ""))

        logger.info("Task %s completed", task_id)
        return {"task_id": task_id, "captions": result_captions}

    except Exception as e:
        logger.error("Failed task %s: %s", task_id, e)
        logger.debug(traceback.format_exc())
        return {
            "task_id": task_id,
            "captions": {s: FALLBACK_CAPTIONS.get(s, "") for s in styles},
        }
    finally:
        if video_path and os.path.exists(video_path):
            os.unlink(video_path)


def main():
    logger.info("=== AMD Hackathon Track 2 - Video Captioning Agent ===")
    logger.info("Model: %s", config.MODEL_ID)
    logger.info("Input: %s", config.INPUT_PATH)
    logger.info("Output: %s", config.OUTPUT_PATH)

    if not os.path.exists(config.INPUT_PATH):
        logger.error("Input file not found: %s", config.INPUT_PATH)
        sys.exit(1)

    with open(config.INPUT_PATH, "r") as f:
        tasks = json.load(f)

    if isinstance(tasks, dict):
        tasks = [tasks]

    logger.info("Found %d tasks", len(tasks))

    device = get_device()
    logger.info("Device: %s", device)
    if device.type == "cuda":
        free_mem = torch.cuda.mem_get_info()[0]
        total_mem = torch.cuda.mem_get_info()[1]
        logger.info("GPU memory: %.1f GB free / %.1f GB total", free_mem / 1e9, total_mem / 1e9)
        if free_mem < 35 * 1e9:
            logger.warning(
                "Only %.1f GB free VRAM - model may not fit. Need ~32GB for INT8 31B model.",
                free_mem / 1e9,
            )

    logger.info("*** PRELOADING MODEL NOW - VRAM WILL BE ALLOCATED ***")
    load_model()
    logger.info("Model preloaded and ready")

    results = []
    for i, task in enumerate(tasks):
        logger.info("Processing task %d/%d", i + 1, len(tasks))
        start = time.time()

        def handler(signum, frame):
            raise TimeoutError("Task timed out")
        signal.signal(signal.SIGALRM, handler)
        signal.alarm(config.PER_CLIP_TIMEOUT)

        try:
            result = _process_single_task(task)
            results.append(result)
        except TimeoutError:
            logger.error("Task %s timed out", task.get("task_id", "unknown"))
            results.append({
                "task_id": task.get("task_id", "unknown"),
                "captions": {
                    s: FALLBACK_CAPTIONS.get(s, "")
                    for s in task.get("styles", config.STYLES)
                },
            })
        except Exception as e:
            logger.error("Unexpected error for task: %s", e)
            results.append({
                "task_id": task.get("task_id", "unknown"),
                "captions": {
                    s: FALLBACK_CAPTIONS.get(s, "")
                    for s in task.get("styles", config.STYLES)
                },
            })
        finally:
            signal.alarm(0)

        elapsed = time.time() - start
        logger.info("Task completed in %.1fs", elapsed)

    os.makedirs(os.path.dirname(config.OUTPUT_PATH) or ".", exist_ok=True)
    with open(config.OUTPUT_PATH, "w") as f:
        json.dump(results, f, indent=2)

    logger.info("Results written to %s", config.OUTPUT_PATH)
    logger.info("=== Agent finished ===")


if __name__ == "__main__":
    main()
