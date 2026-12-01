# Legacy env for ViDAR (third_party/ViDAR README install, scripted).
# torch 1.10 + cu111 supports up to sm_86 (A100/A6000/3090). H100 (sm_90) needs a newer stack.
#   docker build -t navis-vidar -f reference/vidar/Dockerfile .   (from the repo root)
#   apptainer build navis-vidar.sif docker-daemon://navis-vidar:latest
FROM nvidia/cuda:11.1.1-cudnn8-devel-ubuntu20.04

ENV DEBIAN_FRONTEND=noninteractive \
    TORCH_CUDA_ARCH_LIST="7.0;7.5;8.0;8.6" \
    FORCE_CUDA=1
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3.8 python3.8-dev python3-pip git wget ninja-build libgl1 libglib2.0-0 \
    && ln -sf /usr/bin/python3.8 /usr/bin/python \
    && rm -rf /var/lib/apt/lists/*

RUN python -m pip install --upgrade "pip<24" \
 && pip install torch==1.10.1+cu111 torchvision==0.11.2+cu111 torchaudio==0.10.1 \
        -f https://download.pytorch.org/whl/cu111/torch_stable.html \
 && pip install mmcv-full==1.4.0 -f https://download.openmmlab.com/mmcv/dist/cu111/torch1.10.0/index.html \
 && pip install mmdet==2.14.0 mmsegmentation==0.14.1

RUN git clone --branch v0.17.1 --depth 1 https://github.com/open-mmlab/mmdetection3d.git /opt/mmdetection3d \
 && cd /opt/mmdetection3d && python setup.py install

# detectron2 master no longer supports torch 1.10, so pin v0.6.
RUN pip install einops fvcore seaborn iopath==0.1.9 timm==0.6.13 typing-extensions==4.5.0 pylint \
        ipython==8.12 numpy==1.19.5 matplotlib==3.5.2 numba==0.48.0 pandas==1.4.4 \
        scikit-image==0.19.3 setuptools==59.5.0 pyyaml \
 && pip install 'git+https://github.com/facebookresearch/detectron2.git@v0.6'

COPY third_party/ViDAR/third_lib/chamfer_dist /opt/chamfer_dist
RUN cd /opt/chamfer_dist/chamferdist && pip install .

WORKDIR /workspace/navis
