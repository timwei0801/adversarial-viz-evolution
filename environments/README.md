# 環境設置指南

本專案支援兩種開發環境：

| 環境 | 硬體 | 用途 |
|------|------|------|
| **Mac** | MacBook Pro M4 Pro (48GB RAM) | 開發、測試、小規模實驗 |
| **Linux** | Ubuntu 22.04 + 2x A6000 (CUDA 13.0) | 正式訓練、大規模實驗 |

---

## 快速開始

### Mac M4 Pro

```bash
# 1. 進入專案目錄
cd adversarial-viz-evolution

# 2. 執行一鍵安裝腳本
./environments/mac/setup_mac.sh

# 3. 啟動環境
conda activate adviz

# 4. 驗證安裝
python -c "import torch; print(f'MPS available: {torch.backends.mps.is_available()}')"
```

### Linux Server (CUDA)

```bash
# 1. Clone 專案到 server
git clone https://github.com/timwei0801/adversarial-viz-evolution.git
cd adversarial-viz-evolution

# 2. 執行一鍵安裝腳本
./environments/linux/setup_linux.sh

# 3. 重新載入 shell（如果是首次安裝 conda）
source ~/.bashrc

# 4. 啟動環境
conda activate adviz

# 5. 驗證安裝
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}')"
```

---

## 目錄結構

```
environments/
├── mac/
│   ├── environment.yml    # Mac conda 環境定義
│   └── setup_mac.sh       # Mac 一鍵安裝腳本
├── linux/
│   ├── environment.yml    # Linux CUDA 環境定義
│   └── setup_linux.sh     # Linux 一鍵安裝腳本
└── README.md              # 本文件

requirements/
├── base.txt              # 共用依賴
├── mac.txt               # Mac 特定依賴
└── linux-cuda.txt        # Linux CUDA 特定依賴
```

---

## 環境配置詳解

### Conda 環境名稱

兩個環境都使用相同的名稱：`adviz`

### Python 版本

- Python 3.10（兩個環境統一）

### PyTorch 配置

| 環境 | PyTorch 版本 | 加速後端 |
|------|-------------|---------|
| Mac | 2.1 | MPS (Metal Performance Shaders) |
| Linux | 2.1 | CUDA 12.1 |

### LLM 配置

本專案支援多種 LLM 後端：

| 後端 | 說明 | 成本 |
|------|------|------|
| **Ollama** | 本地運行開源模型 | 免費 |
| **Anthropic** | Claude API | 付費 |
| **OpenAI** | GPT API | 付費 |

**推薦配置**：
- 開發測試：使用 Ollama（免費）
- 正式訓練：使用 Claude API（最佳效果）

---

## Ollama 模型推薦

### 文字模型

| 模型 | 大小 | 適用場景 |
|------|------|---------|
| `llama3.2` | 3B | 快速測試 |
| `qwen2.5:7b` | 7B | 日常開發 |
| `qwen2.5:14b` | 14B | Server 訓練 |

### 視覺模型（Vision）

| 模型 | 說明 |
|------|------|
| `llava` | 基礎視覺模型 |
| `llava-llama3` | 較新的視覺模型 |
| `bakllava` | 另一個選擇 |

### 拉取模型

```bash
# 啟動 Ollama
ollama serve

# 拉取模型
ollama pull llama3.2
ollama pull llava
ollama pull qwen2.5:14b  # Server 專用
```

---

## 環境變數配置

1. 複製範例檔：
```bash
cp .env.example .env
```

2. 編輯 `.env`：
```bash
# 必要設定
LLM_PROVIDER=ollama  # 或 "anthropic"

# 如果使用 Claude API
ANTHROPIC_API_KEY=your-key-here

# 如果使用 wandb
WANDB_API_KEY=your-key-here
```

---

## 常見問題

### Mac: MPS 不可用

確保你的 macOS 版本 >= 12.3：
```bash
sw_vers
```

### Linux: CUDA 版本不匹配

PyTorch CUDA 12.1 向前兼容 CUDA 13.0，應該可以正常運作。如果有問題：
```bash
# 檢查 CUDA 版本
nvidia-smi

# 檢查 PyTorch CUDA
python -c "import torch; print(torch.version.cuda)"
```

### Ollama 連接失敗

確保 Ollama 服務正在運行：
```bash
# 啟動服務
ollama serve

# 測試連接
curl http://localhost:11434/api/tags
```

### Pre-commit hooks 失敗

```bash
# 更新 hooks
pre-commit autoupdate

# 手動運行所有 hooks
pre-commit run --all-files
```

---

## 開發工作流程

### 日常開發（Mac）

```bash
# 1. 啟動環境
conda activate adviz

# 2. 啟動 Ollama
ollama serve &

# 3. 開發...

# 4. 提交前運行測試
pytest

# 5. 提交（pre-commit 會自動運行）
git add .
git commit -m "feat: your feature"
git push
```

### 訓練實驗（Linux Server）

```bash
# 1. SSH 到 server
ssh user@163.13.196.166

# 2. 進入專案目錄
cd adversarial-viz-evolution

# 3. 拉取最新代碼
git pull

# 4. 啟動環境
conda activate adviz

# 5. 啟動 Ollama（如果需要）
ollama serve &

# 6. 運行訓練
python experiments/phase1_adversarial.py

# 7. 監控 GPU
watch -n 1 nvidia-smi
```

---

## 同步兩個環境

兩個環境通過 GitHub 同步：

```
Mac (開發) ──push──> GitHub ──pull──> Linux Server (訓練)
```

**注意事項**：
- `.env` 檔案不會同步（在 `.gitignore` 中）
- 兩邊都需要單獨配置環境變數
- 訓練結果（checkpoints, logs）建議用其他方式同步

---

## 相關文件

- [CLAUDE.md](../CLAUDE.md) - 專案開發指南
- [pyproject.toml](../pyproject.toml) - 專案配置
- [.env.example](../.env.example) - 環境變數範例
