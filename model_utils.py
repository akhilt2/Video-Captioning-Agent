import json
import re
import logging
import os

import torch
from transformers import AutoProcessor, AutoModelForMultimodalLM

import config
from prompts import SYSTEM_PROMPT, build_user_prompt

logger = logging.getLogger(__name__)

_model = None
_processor = None
_device = None


def get_device():
    global _device
    if _device is not None:
        return _device

    if torch.cuda.is_available() and torch.cuda.device_count() > 0:
        _device = torch.device("cuda")
        logger.info("Using CUDA/ROCm GPU: %s", torch.cuda.get_device_name(0))
    elif hasattr(torch, 'version') and getattr(torch.version, 'hip', None):
        _device = torch.device("cuda")
        logger.info("Using ROCm HIP GPU (hip=%s)", torch.version.hip)
    else:
        _device = torch.device("cpu")
        logger.warning("WARNING: No GPU detected, falling back to CPU. This will be very slow.")
    return _device


def load_model():
    global _model, _processor
    if _model is not None:
        return _model, _processor

    device = get_device()
    logger.info("Loading model: %s", config.MODEL_ID)
    logger.info("*** MODEL LOADING STARTING - VRAM WILL BE ALLOCATED NOW ***")

    kwargs = {
        "trust_remote_code": True,
        "low_cpu_mem_usage": True,
        "dtype": torch.bfloat16,
    }

    if device.type == "cuda":
        kwargs["device_map"] = "auto"
        try:
            free_mem = torch.cuda.mem_get_info()[0]
            total_mem = torch.cuda.mem_get_info()[1]
            logger.info("GPU memory: %.1f GB free / %.1f GB total", free_mem / 1e9, total_mem / 1e9)
            max_memory = {0: f"{int(free_mem * 0.90 / 1e9)}GiB", "cpu": "40GiB"}
            kwargs["max_memory"] = max_memory
        except Exception as e:
            logger.warning("Could not get GPU memory info: %s", e)
    else:
        kwargs["device_map"] = "cpu"
        logger.warning("Loading model on CPU - inference will be extremely slow")

    if config.HF_TOKEN:
        kwargs["token"] = config.HF_TOKEN

    _processor = AutoProcessor.from_pretrained(
        config.MODEL_ID, trust_remote_code=True,
        token=config.HF_TOKEN if config.HF_TOKEN else None
    )

    _model = AutoModelForMultimodalLM.from_pretrained(config.MODEL_ID, **kwargs)
    _model.eval()

    logger.info("Model loaded successfully")
    if device.type == "cuda":
        try:
            allocated = torch.cuda.memory_allocated() / 1e9
            reserved = torch.cuda.memory_reserved() / 1e9
            logger.info("VRAM allocated: %.1f GB, reserved: %.1f GB", allocated, reserved)
        except Exception:
            pass

    return _model, _processor


def _parse_json_response(text):
    text = text.strip()
    json_match = re.search(r'\{[^{}]*\}', text, re.DOTALL)
    if json_match:
        try:
            return json.loads(json_match.group())
        except json.JSONDecodeError:
            pass

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    cleaned = text
    if cleaned.startswith("```"):
        cleaned = re.sub(r'^```(?:json)?\s*', '', cleaned)
        cleaned = re.sub(r'\s*```$', '', cleaned)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass

    return None


def _extract_captions(text):
    parsed = _parse_json_response(text)
    if parsed and isinstance(parsed, dict):
        return {
            k: v.strip().replace("\\'", "'").replace("\\\\", "\\") if isinstance(v, str) else str(v).strip()
            for k, v in parsed.items()
        }
    return None


def _fix_style_keys(captions):
    key_map = {
        "humorous-tech": "humorous_tech",
        "humorous-non-tech": "humorous_non_tech",
        "humorous_non_tech": "humorous_non_tech",
        "humorous_tech": "humorous_tech",
    }
    fixed = {}
    for k, v in captions.items():
        mapped = key_map.get(k, k)
        fixed[mapped] = v
    return fixed


def generate_captions(frames):
    model, processor = load_model()
    device = get_device()

    user_prompt = build_user_prompt()

    content = []
    for frame in frames:
        content.append({"type": "image", "image": frame})
    content.append({"type": "text", "text": user_prompt})

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": content},
    ]

    inputs = processor.apply_chat_template(
        messages,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
        add_generation_prompt=True,
        enable_thinking=config.ENABLE_THINKING,
    ).to(device)

    input_len = inputs["input_ids"].shape[-1]

    with torch.inference_mode():
        generate_kwargs = {
            "max_new_tokens": config.MAX_NEW_TOKENS,
            "temperature": config.TEMPERATURE,
            "top_p": config.TOP_P,
            "top_k": config.TOP_K,
            "do_sample": True,
        }
        outputs = model.generate(**inputs, **generate_kwargs)

    response = processor.decode(outputs[0][input_len:], skip_special_tokens=True)

    parsed = processor.parse_response(response) if hasattr(processor, "parse_response") else None
    if parsed:
        text = str(parsed)
    else:
        text = response

    logger.debug("Raw model output: %s", text[:500])

    captions = _extract_captions(text)
    if captions:
        captions = _fix_style_keys(captions)

    if not captions:
        logger.warning("Failed to parse JSON, trying line-by-line extraction")
        captions = {}
        for style in config.STYLES:
            pattern = rf'"({style})"\s*:\s*"([^"]*)"'
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                captions[style] = match.group(2).strip().replace("\\'", "'").replace("\\\\", "\\")

    if not captions:
        logger.error("Could not parse captions from model output")
        captions = {s: "" for s in config.STYLES}

    for style in config.STYLES:
        if style not in captions or not captions[style]:
            captions[style] = captions.get(style, "")

    del outputs
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {s: captions.get(s, "") for s in config.STYLES}
