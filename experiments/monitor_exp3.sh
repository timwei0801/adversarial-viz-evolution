#!/bin/bash
# Monitor Exp3 LoRA Fine-tuning experiment progress
# Usage: bash experiments/monitor_exp3.sh

LOG="/mnt/nfs/maokao_3/adversarial-viz-evolution/experiments/exp3_full_run.log"

echo "=== Exp3 LoRA Fine-tuning Monitor ==="
echo ""

# Check if process is running
PID=$(pgrep -f "exp3_lora_finetune.py" | head -1)
if [ -n "$PID" ]; then
    echo "Status: RUNNING (PID: $PID)"
    RUNTIME=$(ps -o etime= -p $PID 2>/dev/null)
    echo "Runtime: $RUNTIME"
else
    echo "Status: NOT RUNNING"
fi
echo ""

# Show epoch progress
echo "=== Epoch Progress ==="
grep "Phase 1 Epoch" "$LOG" 2>/dev/null | tail -5
echo ""

# Show LoRA fine-tuning events
echo "=== LoRA Fine-tuning Events ==="
grep -E "Triggering LoRA|SFT training completed|GGUF model saved|Ollama model registered|fine-tuning failed|Switching" "$LOG" 2>/dev/null | tail -10
echo ""

# Show accuracy summary
echo "=== Latest Accuracy ==="
grep -E "Final Accuracy|Max Accuracy|Epochs completed|Duration|LoRA fine-tune runs" "$LOG" 2>/dev/null | tail -10
echo ""

# Show seed progress
echo "=== Seed Progress ==="
grep -E "Run [0-9]+/[0-9]+|Experiment 3 completed" "$LOG" 2>/dev/null
echo ""

# Show result files
echo "=== Result Files ==="
ls -la /mnt/nfs/maokao_3/adversarial-viz-evolution/experiments/results/exp3_* 2>/dev/null
echo ""

# Show GPU usage
echo "=== GPU Usage ==="
nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits 2>/dev/null
