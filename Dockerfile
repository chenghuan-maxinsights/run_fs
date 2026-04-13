# ─────────────────────────────────────────────────────────────
# Fast-FoundationStereo mcap pipeline
# Base: PyTorch 2.4.1 + CUDA 12.1
# ─────────────────────────────────────────────────────────────
FROM pytorch/pytorch:2.4.1-cuda12.1-cudnn9-runtime

# 避免 apt 互動提示
ENV DEBIAN_FRONTEND=noninteractive

# 系統依賴
RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Python 依賴（只裝 pipeline 需要的，不裝 ROS）
RUN pip install --no-cache-dir \
    numpy==2.4.2 \
    opencv-python-headless==4.13.0.92 \
    pillow==12.1.0 \
    av==17.0.0 \
    mcap==1.3.1 \
    mcap-protobuf-support==0.5.4 \
    protobuf==7.34.1 \
    omegaconf==2.3.0 \
    einops==0.8.2 \
    timm==1.0.24 \
    xformers==0.0.28.post1 \
    tqdm==4.67.3 \
    matplotlib==3.10.8 \
    scipy==1.17.0 \
    open3d==0.19.0 \
    huggingface_hub==1.4.1 \
    safetensors==0.7.0

# 複製 pipeline 程式碼
COPY main.py .
COPY extract_images.py .
COPY extract_images_av.py .
COPY depth_to_mcap.py .
COPY undistort_stereo_fisheye_manual.py .

# 複製 Fast-FoundationStereo repo（不含 weights）
COPY Fast-FoundationStereo/ ./Fast-FoundationStereo/

# weights 由使用者 mount 進來，不打包進 image
# 預設 weights 路徑：/app/Fast-FoundationStereo/weights/

# 讓 Python 找得到 FFS modules
ENV PYTHONPATH="/app/Fast-FoundationStereo:${PYTHONPATH}"

# 預設入口
ENTRYPOINT ["python", "main.py"]
CMD ["--help"]
