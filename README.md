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

## 模型選用

- 影像分類 (Classify)、物件偵測 (Detect)、旋轉框偵測 (OBB)、姿態估計 (Pose)、實例分割 (Segment)、語意分割 (Semantic) 可參考 [模型設定](ultralytics/cfg/models/)。
- 開放詞彙偵測可參考 YOLO-World、YOLOE，分割可參考 YOLOE。RGB 和紅外線影像融合可參考 `yolov11-RGBIR.yaml`，輸入為 6 通道。
- YOLO11 的 D-FINE、DEIM 偵測版本使用專案內的 RT-DETRv4 解碼器。DEIM-RTMO 姿態版本在 RTMO 加入配對感知分類損失。YOLO-Master 的 MoA、MoT 使用本專案的注意力模組，載入其他實作的權重前請先確認架構。
- [DINO](ultralytics/cfg/models/dino/Detect/) 用於物件偵測，[MaskDINO](ultralytics/cfg/models/dino/Segment/) 用於實例分割。可搭配 HGNetv2、DINOv3、GTR、H2ViT 或 LoopDVR，另有 HGNetv2 搭配 AIFI 的範例。
- [H2-DETR](ultralytics/cfg/models/h2detr/) 提供 S、M、L、X 四種規模。物件偵測可搭配 YOLO、RT-DETRv4 或 ECDet，姿態估計及實例分割可搭配 RT-DETRv4，旋轉框偵測可搭配 RiO-DETRv2。
- YOLO12 影像分類原有的 `yolo12-cls.yaml` 預設為 80 類，`yolo12-cls-upstream.yaml` 預設為 1,000 類。

## 檢查模型

在專案根目錄檢查全部模型，或指定單一設定檔
```bash
python -m tools.check_models --device cuda --predict --report models.jsonl
python -m tools.check_models 26/Detect/yolo26-MambaVision.yaml --device cuda
```

逐一載入 YAML，以預設模型規模檢查任務、輸入及前向推論結果。加上 `--predict` 會一併檢查 `YOLO.predict()`。同名模型請指定完整路徑。部分模型首次載入會下載預訓練權重。訓練及準確率需另外使用資料集驗證。

> [!TIP]
> - RT-DETRv4 蒸餾可參考 [RTDETRv4_ULTRALYTICS_GUIDE.md](RTDETRv4_ULTRALYTICS_GUIDE.md)。
> - 可以搭配 [YOLO_tools](https://github.com/Chriz122/YOLO_tools) 的 toolbox 訓練、標註處理及評估。
> - 第三方模型及模組可參考 [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md)。
