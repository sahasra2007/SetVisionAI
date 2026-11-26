# GPU image for the SetVisionAI app. Build:  docker build -t setd .
# Run:  docker run --gpus all -p 7860:7860 -v setd_models:/models -v setd_store:/app/store -e SETD_AUTH=studio:change-me setd
# (needs an NVIDIA GPU, the NVIDIA driver and the NVIDIA Container Toolkit on the host; check the base tag still exists)
FROM pytorch/pytorch:2.4.0-cuda12.1-cudnn9-runtime
ENV DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1 HF_HOME=/models GRADIO_SERVER_NAME=0.0.0.0
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt .
# the base image already has torch/torchvision
RUN grep -v -E "^(torch|torchvision)\b" requirements.txt > req.txt && pip install --no-cache-dir -r req.txt
COPY . .
VOLUME ["/models", "/app/store"]
EXPOSE 7860
CMD ["python", "app.py", "--preload"]
