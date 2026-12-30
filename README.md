# Ultralytics Ultra - 模型大大大禮包

[English](README_en.md)

[ultralytics_pro](https://github.com/Chriz122/ultralytics_pro) 的 Linux 版本，包含 YOLOv3 ~ YOLO26、YOLO-Master、YOLO-ULM、YOLO-World、YOLOE、RT-DETR、RT-DETRv4、LoopDVR、DINO、MaskDINO、H2-DETR、MambaVision 等模型。

## 使用說明

建議版本
- Linux x86_64、Python 3.11、CUDA 12.8、PyTorch 2.8.0、torchvision 0.23.0

在專案根目錄安裝
```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -e .
python -m pip install -r requirements-mamba.txt
python -m pip check
```

> [!IMPORTANT]
> - `pip install -e .` 會依照 [requirements.txt](requirements.txt) 安裝相依套件。Pro 和 Ultra 都使用 `ultralytics`，請分開建立虛擬環境。
> - [requirements-mamba.txt](requirements-mamba.txt) 包含 Mamba、causal-conv1d、selective_scan_rh 及 NATTEN，適用於上述 Linux 及 CUDA 環境。使用其他版本時，請依照 [PyTorch](https://pytorch.org/get-started/locally/) 版本及 C++ ABI 選擇相符的 wheel。
> - 使用 DINOv3 骨幹或進行 DINOv3 蒸餾時，請先執行 `python -m pip install -e ".[dinov3]"`。第一次使用時會下載對應的預訓練權重。

> [!TIP]
> - RT-DETRv4 蒸餾可參考 [RTDETRv4_ULTRALYTICS_GUIDE.md](RTDETRv4_ULTRALYTICS_GUIDE.md)。
> - 可以搭配 [YOLO_tools](https://github.com/Chriz122/YOLO_tools) 的 toolbox 訓練、標註處理及評估。
> - 第三方模型及模組可參考 [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md)。
