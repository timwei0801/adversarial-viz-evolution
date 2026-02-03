# GPU 伺服器設定指南

本文件說明如何在 Linux GPU 伺服器上設定專案環境並執行 Phase 1 對抗訓練實驗。

## 目錄
1. [環境需求](#環境需求)
2. [Conda 環境設定](#conda-環境設定)
3. [Ollama 設定](#ollama-設定)
4. [專案設定](#專案設定)
5. [驗證安裝](#驗證安裝)
6. [執行實驗](#執行實驗)
7. [疑難排解](#疑難排解)

---

## 環境需求

### 硬體需求
- **GPU**: NVIDIA GPU (建議 24GB+ VRAM，如 A6000, A100, RTX 4090)
- **RAM**: 32GB+ 建議
- **Storage**: 50GB+ 可用空間（模型檔案約 20-30GB）

### 軟體需求
- **OS**: Linux (Ubuntu 20.04/22.04 建議)
- **CUDA**: 12.1+ (已安裝並配置)
- **Driver**: NVIDIA Driver 525+
- **Conda**: Miniconda3 或 Anaconda

---

## Conda 環境設定

### 步驟 1：Clone 專案
```bash
git clone https://github.com/timwei0801/adversarial-viz-evolution.git
cd adversarial-viz-evolution
```

### 步驟 2：建立 Conda 環境
```bash
# 使用 Linux 專用的 environment.yml
conda env create -f environments/linux/environment.yml

# 啟動環境
conda activate adviz
```

### 步驟 3：驗證 PyTorch GPU 支援
```bash
python -c "import torch; print(f'PyTorch: {torch.__version__}'); print(f'CUDA available: {torch.cuda.is_available()}'); print(f'GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"N/A\"}')"
```

預期輸出：
```
PyTorch: 2.1.x
CUDA available: True
GPU: NVIDIA A6000
```

### 步驟 4：安裝專案（editable mode）
```bash
pip install -e .
```

---

## Ollama 設定

本專案預設使用 Ollama 作為 LLM backend，適合 GPU 伺服器的本地推理。

### 步驟 1：安裝 Ollama

```bash
# 下載並安裝 Ollama
curl -fsSL https://ollama.com/install.sh | sh

# 確認安裝
ollama --version
```

### 步驟 2：啟動 Ollama 服務

```bash
# 前景執行（測試用）
ollama serve

# 或背景執行
nohup ollama serve > ollama.log 2>&1 &

# 檢查服務是否運行
curl http://localhost:11434/api/tags
```

### 步驟 3：下載所需模型

```bash
# 文字模型（擇一，建議 qwen2.5）
ollama pull qwen2.5:14b      # 推薦：性能好、中文支援佳
ollama pull llama3.2:latest  # 備選：Meta 最新模型
ollama pull mistral:latest   # 備選：輕量但強大

# 視覺模型（用於 Blue Agent 圖表分析）
ollama pull llava:13b        # 推薦：視覺理解能力強
ollama pull bakllava:latest  # 備選：LLaVA 變體

# 確認模型已下載
ollama list
```

### 建議的模型組合

| 用途 | 模型 | VRAM 需求 | 說明 |
|------|------|-----------|------|
| 文字生成 | `qwen2.5:14b` | ~12GB | 中文理解佳、推理能力強 |
| 視覺分析 | `llava:13b` | ~14GB | 圖表分析效果好 |
| 輕量備選 | `qwen2.5:7b` + `llava:7b` | ~8GB each | VRAM 不足時使用 |

### 步驟 4：設定 Ollama 環境變數（可選）

```bash
# 設定 Ollama 監聽所有介面（如需遠端存取）
export OLLAMA_HOST=0.0.0.0:11434

# 設定模型存放路徑（如需自定義）
export OLLAMA_MODELS=/path/to/models
```

---

## 專案設定

### 步驟 1：建立環境變數檔案

```bash
cp .env.example .env
```

### 步驟 2：編輯 `.env` 檔案

```bash
# .env 內容
# LLM 提供者設定
PROVIDER=ollama

# Ollama 設定
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_TEXT_MODEL=qwen2.5:14b
OLLAMA_VISION_MODEL=llava:13b
OLLAMA_TIMEOUT=120

# Wandb 設定（可選，用於實驗追蹤）
WANDB_API_KEY=your_wandb_api_key
WANDB_PROJECT=adversarial-viz-evolution

# 如果要使用 Anthropic API（可選）
# ANTHROPIC_API_KEY=your_api_key
```

### 步驟 3：建立輸出目錄

```bash
mkdir -p outputs checkpoints logs
```

---

## 驗證安裝

### 執行驗證腳本

```bash
# 驗證 LLM 連線
python -c "
from src.llm import create_llm_client_sync, LLMProvider
client = create_llm_client_sync(provider=LLMProvider.OLLAMA)
print('Health check:', client.health_check())
print('Available models:', client.list_models())
"

# 執行 dry-run 測試
python experiments/run_experiment.py --exp 1 --dry-run
```

### 預期輸出

```
Health check: True
Available models: ['qwen2.5:14b', 'llava:13b', ...]

============================================================
Running Experiment 1
============================================================
...
Dry run completed successfully!
Final Blue Accuracy: x.xxx
Final Red Win Rate: x.xxx
```

### 執行單元測試

```bash
pytest tests/ -v --tb=short
```

---

## 執行實驗

### Issue #14 Part B：實驗執行清單

#### 實驗 1：基礎對抗訓練
```bash
# 完整訓練（100 epochs）
python experiments/run_experiment.py --exp 1

# 或指定較少 epochs 先測試
python experiments/run_experiment.py --exp 1 --epochs 10 --episodes 10
```

#### 實驗 2：課程學習比較
```bash
# 自動執行兩個 variants（with/without curriculum）
python experiments/run_experiment.py --exp 2
```

#### 實驗 3：LLM 比較（可選，需要 API Key）
```bash
# 僅使用 Ollama 變體
python experiments/run_experiment.py --exp 3 --variant ollama_both

# 如果有 Anthropic API Key
python experiments/run_experiment.py --exp 3 --variant claude_both
```

#### 實驗 4：超參數搜索
```bash
python experiments/run_experiment.py --exp 4 --n-trials 20
```

### 分析結果

```bash
# 分析實驗 1 結果
python experiments/analyze_results.py --exp 1 --report --plot

# 比較實驗 2 的兩個 variants
python experiments/analyze_results.py --exp 2 --compare

# 產生完整報告
python experiments/analyze_results.py --all --report
```

### 使用 Screen/Tmux 執行長時間訓練

```bash
# 使用 screen
screen -S training
python experiments/run_experiment.py --exp 1
# Ctrl+A, D 離開 screen

# 重新連接
screen -r training
```

---

## 疑難排解

### 問題 1：CUDA out of memory

```bash
# 解決方案 1：使用較小的模型
export OLLAMA_TEXT_MODEL=qwen2.5:7b
export OLLAMA_VISION_MODEL=llava:7b

# 解決方案 2：減少 batch size
python experiments/run_experiment.py --exp 1 --batch-size 16

# 解決方案 3：清理 GPU 記憶體
nvidia-smi  # 查看 GPU 使用狀況
```

### 問題 2：Ollama 連線失敗

```bash
# 檢查 Ollama 服務是否運行
curl http://localhost:11434/api/tags

# 重啟 Ollama
pkill ollama
ollama serve
```

### 問題 3：模型載入緩慢

```bash
# 預先載入模型（保持在記憶體中）
curl http://localhost:11434/api/generate -d '{"model": "qwen2.5:14b", "prompt": "Hello"}'
curl http://localhost:11434/api/generate -d '{"model": "llava:13b", "prompt": "Hi", "images": []}'
```

### 問題 4：Conda 環境問題

```bash
# 重建環境
conda deactivate
conda env remove -n adviz
conda env create -f environments/linux/environment.yml
conda activate adviz
```

---

## 監控訓練

### GPU 使用監控

```bash
# 即時監控
watch -n 1 nvidia-smi

# 或使用 nvitop（更好的介面）
pip install nvitop
nvitop
```

### Wandb 監控

訓練過程會自動記錄到 Wandb，可在 https://wandb.ai 查看：
- 訓練曲線
- Blue Accuracy / Red Win Rate
- Curriculum Level 變化
- 資源使用量

---

## 快速指令參考

```bash
# 環境啟動
conda activate adviz

# 啟動 Ollama
ollama serve &

# Dry-run 測試
python experiments/run_experiment.py --exp 1 --dry-run

# 完整訓練
python experiments/run_experiment.py --exp 1

# 分析結果
python experiments/analyze_results.py --exp 1 --report --plot

# 執行測試
pytest tests/ -v
```
