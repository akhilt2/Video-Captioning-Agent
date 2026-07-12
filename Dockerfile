FROM ubuntu:22.04

LABEL maintainer="AMD Hackathon Track 2"
LABEL description="Video Captioning Agent using Gemma-4-31B-it INT8"

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV HF_HOME=/app/hf_cache
ENV HF_XET_HIGH_PERFORMANCE=1
ENV LD_LIBRARY_PATH=/usr/local/lib/python3.10/dist-packages/torch/lib:${LD_LIBRARY_PATH}

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 python3-dev python3-pip \
    libgl1-mesa-glx libglib2.0-0 \
    libsndfile1 ffmpeg \
    libnuma-dev libelf1 \
    && rm -rf /var/lib/apt/lists/* \
    && ln -sf /usr/bin/python3 /usr/bin/python

RUN pip3 install --no-cache-dir --upgrade pip setuptools wheel

RUN pip3 install --no-cache-dir torch==2.6.0 torchvision==0.21.0 \
    --extra-index-url https://download.pytorch.org/whl/rocm6.2.4 \
    && rm -rf /usr/local/lib/python3.10/dist-packages/torch/lib/librccl* \
    && rm -rf /usr/local/lib/python3.10/dist-packages/torch/lib/librocsparse* \
    && rm -rf /usr/local/lib/python3.10/dist-packages/torch/lib/libmagma* \
    && rm -rf /usr/local/lib/python3.10/dist-packages/torch/lib/librocsolver* \
    && rm -rf /usr/local/lib/python3.10/dist-packages/torch/lib/libaotriton* \
    && rm -rf /usr/local/lib/python3.10/dist-packages/torch/lib/libcholmod* \
    && rm -rf /usr/local/lib/python3.10/dist-packages/torch/lib/libsatlas* \
    && rm -rf /usr/local/lib/python3.10/dist-packages/torch/include \
    && rm -rf /usr/local/lib/python3.10/dist-packages/torch/share \
    && rm -rf /usr/local/lib/python3.10/dist-packages/torch/test \
    && rm -rf /usr/local/lib/python3.10/dist-packages/torchgen \
    && rm -rf /usr/local/lib/python3.10/dist-packages/torch/bin \
    && find /usr/local/lib/python3.10/dist-packages/torch -name "*.h" -delete \
    && find /usr/local/lib/python3.10/dist-packages/torch -name "*.hpp" -delete \
    && find /usr/local/lib/python3.10/dist-packages/torch -name "*.pyc" -delete \
    && find /usr/local/lib/python3.10/dist-packages -name "__pycache__" -type d -exec rm -rf {} + 2>/dev/null; true

RUN pip3 install --no-cache-dir \
    "transformers>=5.10.0" \
    "accelerate>=1.0.0" \
    "opencv-python-headless>=4.8.0" \
    "Pillow>=10.0.0" \
    "httpx>=0.27.0" \
    "hf-transfer" \
    "compressed-tensors>=0.15.0,<0.17.0" \
    "numpy>=1.24.0" \
    "sympy==1.13.1" \
    && find /usr/local/lib/python3.10/dist-packages -name "__pycache__" -type d -exec rm -rf {} + 2>/dev/null; true

WORKDIR /app
COPY agent.py video_utils.py model_utils.py prompts.py config.py entrypoint.sh ./
RUN chmod +x /app/entrypoint.sh

RUN mkdir -p /input /output /app/hf_cache

ENTRYPOINT ["/app/entrypoint.sh"]
