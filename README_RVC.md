# RVC 一鍵歌曲轉換工具

基於 [Retrieval-based-Voice-Conversion-WebUI](https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI) 的一鍵式歌曲翻唱服務。

上傳一首歌，自動完成：**人聲分離 (UVR5) → 聲轉聲 (RVC) → 伴奏混音** 三步流程。

## 快速啟動

```bash
./run_rvc.sh
```

服務啟動後在 `http://<IP>:7867` 提供 Gradio WebUI。

## 環境管理 (uv)

本專案使用 [uv](https://docs.astral.sh/uv/) 管理 Python 依賴，所有版本由 `uv.lock` 鎖定。

```bash
# 首次建立環境（約 30 秒）
uv sync --python 3.10 --no-install-project

# 環境損壞時重建
rm -rf .venv && uv sync --python 3.10 --no-install-project

# 新增套件（會自動更新 pyproject.toml 和 uv.lock）
uv add <package_name>

# 移除套件
uv remove <package_name>
```

## 輸出檔案位置

每次轉換的結果存放在：

```
TEMP_ONECLICK/<session_id>/
├── vocal_*.wav              # 分離後的原始人聲
├── instrument_*.wav         # 分離後的伴奏
├── converted_vocal.wav      # RVC 轉換後的人聲
└── <模型名>_<歌名>_remix.mp3  # 最終混音成品
```

> **注意**：這些檔案不會自動清理，長期使用請定期清理：
> ```bash
> rm -rf TEMP_ONECLICK/*/
> ```

## 專案結構

```
├── pyproject.toml          # 依賴定義（uv 管理）
├── uv.lock                 # 版本鎖定檔
├── run_rvc.sh              # 啟動腳本
├── one_click_infer.py      # 主程式（Gradio WebUI + 一鍵 pipeline）
├── assets/
│   ├── weights/            # RVC 聲音模型 (.pth)
│   └── uvr5_weights/       # UVR5 人聲分離模型
├── infer/                  # 推理核心模組
│   └── modules/
│       ├── vc/             # 聲轉聲 (Voice Conversion)
│       └── uvr5/           # 人聲分離 (UVR5)
├── logs/                   # 訓練日誌與索引檔
├── TEMP_ONECLICK/          # 生成結果暫存
└── TEMP/                   # UVR5 中間暫存
```

## GPU 需求

- 需要 NVIDIA GPU（CUDA 12.x）
- 目前配置：NVIDIA A10 (24GB VRAM)
- PyTorch 2.9.0 + CUDA 12.8

## 可用模型

### RVC 聲音模型（`assets/weights/`）
放入 `.pth` 模型檔即可在前端選擇。

### UVR5 分離模型（`assets/uvr5_weights/`）
- HP2 / HP3 / HP5 系列 — 人聲 vs 伴奏分離
- VR-DeEcho 系列 — 去回音/去混響
- onnx_dereverb_By_FoxJoy — MDXNet 去混響

## 常見問題

**Q: 轉換失敗顯示 Broken pipe**
A: 檢查 `websockets` 版本，需為 11.x（`uv sync` 會自動安裝正確版本）。

**Q: 想換 CUDA 版本**
A: 修改 `pyproject.toml` 中 `[[tool.uv.index]]` 的 URL（如 `cu124`），然後重新 `uv lock && uv sync`。

**Q: 磁碟空間不足**
A: 清理 `TEMP_ONECLICK/` 和 `TEMP/` 目錄。
