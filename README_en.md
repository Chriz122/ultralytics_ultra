# Ultralytics Ultra - Model Collection

[繁體中文](README.md)

This Linux version of [ultralytics_pro](https://github.com/Chriz122/ultralytics_pro) includes YOLOv3 through YOLO26, YOLO-Master, YOLO-ULM, YOLO-World, YOLOE, RT-DETR, RT-DETRv4, LoopDVR and MambaVision.

## Installation

Recommended environment
- Linux x86_64, Python 3.11, CUDA 12.8, PyTorch 2.8.0 and torchvision 0.23.0

Run these commands from the repository root.
```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -e .
python -m pip install -r requirements-mamba.txt
python -m pip check
```

> [!IMPORTANT]
> - `pip install -e .` installs the dependencies in [requirements.txt](requirements.txt). Use separate virtual environments for Pro and Ultra because both use the `ultralytics` package.
> - [requirements-mamba.txt](requirements-mamba.txt) includes Mamba, causal-conv1d, selective_scan_rh and NATTEN for the Linux and CUDA environment above. For other environments, choose wheels that match your [PyTorch](https://pytorch.org/get-started/locally/) build and C++ ABI.

## Choosing a model

- Browse the [model configurations](ultralytics/cfg/models/) for image classification (Classify), object detection (Detect), oriented bounding boxes (OBB), pose estimation (Pose), instance segmentation (Segment) and semantic segmentation (Semantic).
- See YOLO-World and YOLOE for open-vocabulary detection and YOLOE for segmentation. For RGB and infrared fusion, `yolov11-RGBIR.yaml` expects six input channels.
- The YOLO11 D-FINE and DEIM detectors use the RT-DETRv4 decoder in this repository. DEIM-RTMO adds a match-aware classification loss to RTMO. YOLO-Master uses local implementations of MoA and MoT. Check architecture compatibility before loading weights from other implementations.

## Checking models

Run all configurations or a single file from the repository root.
```bash
python -m tools.check_models --device cuda --predict --report models.jsonl
python -m tools.check_models 26/Detect/yolo26-MambaVision.yaml --device cuda
```

The script loads each YAML at its default scale and checks the task, input and forward pass. Add `--predict` to also check `YOLO.predict()`. Use full paths for models that share a filename. Some models download pretrained weights on first use. Training and accuracy require separate validation on a dataset.

> [!TIP]
> - See [RTDETRv4_ULTRALYTICS_GUIDE.md](RTDETRv4_ULTRALYTICS_GUIDE.md) for RT-DETRv4 distillation.
> - Use [YOLO_tools](https://github.com/Chriz122/YOLO_tools) for training, annotation processing and evaluation.
> - See [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md) for third-party models and modules.
