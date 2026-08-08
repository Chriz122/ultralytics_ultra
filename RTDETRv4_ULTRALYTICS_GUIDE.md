# 在 Ultralytics 8.4.101 使用 RT-DETRv4 DSI/GAM

本修改把 RT-DETRv4 的「訓練期語意蒸餾」移植到附件提供的 YOLOv11-AIFI-CCFM 架構。DINOv3-ViT-B/16 由 LightlyTrain 載入並全程凍結；推論模型仍是原本的 YOLO Detect 網路，不會攜帶 DINOv3 或線性投影器。

## 實作對應

- 學生特徵：只掛接 `yolov11-AIFI-CCFM.yaml` 的第 12 層 AIFI 輸出，步幅為 32；通道數依 `n/s/m/l/x` 寬度倍率分別為 `64/128/256/256/384`。
- 教師特徵：LightlyTrain `dinov3/vitb16`，先做 ImageNet normalization 與 2 倍平均池化，再取 ViT-B/16 的 dense patch features；輸出通道數為 768、有效步幅為 32。
- DSI 投影器：逐 patch 的單層 `nn.Linear(C_AIFI, 768)`，輸入維度會由實際 AIFI 層自動取得。
- DSI 損失：`mean(1 - cosine_similarity(projector(F_AIFI), F_DINOv3))`；若空間大小不同，教師特徵會雙線性插值到 AIFI 大小。
- 總損失：`L_det + lambda_DSI * L_DSI`，並沿用 Ultralytics 原本的 batch scaling。
- GAM：每個 optimizer step 在 AMP unscale 與 gradient clipping 後，統計 AIFI 參數佔全部可訓練參數之 L1 gradient norm 百分比；每個 epoch（含 DDP rank）取平均，再依官方 odds-ratio 規則更新下一個 epoch 的 `lambda_DSI`。
- 進入 Ultralytics 的 `close_mosaic` 訓練收尾階段後，DSI 權重回到該尺度的預設值，對應官方實作在 `stop_epoch` 後的行為。
- 儲存與續訓：可續訓 checkpoint 保留學生與 DSI projector，但不保存 DINOv3；續訓時會由 `distill_model` 重建教師。最終 `best.pt`/`last.pt` 會拆除整個蒸餾 wrapper，只留下可直接推論/匯出的學生模型。

## 安裝

在專案根目錄執行：

```bash
pip install -e ".[rtdetrv4]"
```

此 extra 固定使用 `lightly-train>=0.16.4,<0.17`，因為目前取得未分類 DINOv3 dense features 所需的是 LightlyTrain 的內部 model-wrapper API。第一次建立教師時，LightlyTrain 會下載 `dinov3/vitb16` 的 LVD-1689M 預訓練權重。

## 訓練

Nano 尺度（未指定尺度的基礎 YAML 也會預設為 Nano）：

```bash
yolo detect train \
  model=ultralytics/cfg/models/11/yolov11n-AIFI-CCFM.yaml \
  data=path/to/data.yaml \
  distill_model=dinov3/vitb16 \
  distill_type=rtdetrv4 \
  imgsz=640 \
  epochs=100 \
  batch=16
```

Python 範例（先載入標準 YOLO11 的可相容 backbone 權重）：

```python
from ultralytics import YOLO

model = YOLO("ultralytics/cfg/models/11/yolov11n-AIFI-CCFM.yaml")
model.load("yolo11n.pt")
model.train(
    data="path/to/data.yaml",
    distill_model="dinov3/vitb16",
    distill_type="rtdetrv4",
    imgsz=640,
    epochs=100,
    batch=16,
)
```

將檔名中的尺度字母換成 `s`、`m`、`l` 或 `x` 即可使用其他尺度，例如 `yolov11s-AIFI-CCFM.yaml`。Ultralytics 會將尺度化檔名解析到同一份基礎 YAML。

## GAM 預設值

| YOLO 尺度 | 初始 DSI 權重 | `gam_rho` (%) | `gam_delta` (百分點) | 零梯度/收尾階段預設權重 |
|---|---:|---:|---:|---:|
| n | 5 | 11 | 1 | 20 |
| s | 5 | 11 | 1 | 20 |
| m | 5 | 3.5 | 0.25 | 15 |
| l | 15 | 2 | 0.1 | 15 |
| x | 20 | 2 | 0.25 | 20 |

RT-DETRv4 沒有 Nano 配方，因此 `n` 明確沿用 Small 配方。可由訓練參數覆寫：

```bash
dsi_weight=5 gam_enabled=True gam_rho=11 gam_delta=1 gam_default_weight=20
```

若 `distill_model` 以 `dinov3/` 開頭，可省略 `distill_type=rtdetrv4`，建構器會自動判斷。仍建議明確指定，讓實驗設定更容易重現。

## 驗證與限制

執行本修改新增的離線測試（使用假的 dense teacher，不下載大型權重）：

```bash
pytest -q tests/test_rtdetrv4_distillation.py
```

實際訓練前建議先用小資料集跑一個 epoch，確認日誌中出現 `dsi_loss`、`gam/aifi_grad_pct` 與 `gam/dsi_weight`。

這是把論文的 DSI/GAM 方法移植到「YOLO11 + AIFI + CCFM + Detect head」，不是把 YOLO Detect decoder 替換成完整 RT-DETRv4/DFINE decoder。因此它能驗證相同的教師對齊與梯度自適應思想，但 AP、速度與論文表格不可視為同一架構的直接重現。

參考來源：

- [RT-DETRv4 官方程式碼](https://github.com/RT-DETRs/RT-DETRv4)
- [RT-DETRv4 論文](https://arxiv.org/abs/2510.25257)
- [LightlyTrain DINOv3 模型文件](https://docs.lightly.ai/train/stable/pretrain_distill/models/dinov3.html)
