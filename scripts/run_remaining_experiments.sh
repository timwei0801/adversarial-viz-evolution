#!/bin/bash
# Issue #41: 自動執行剩餘實驗
# 等 exp1 seed=456 完成 → 殺進程 → 依序跑 exp2
set -e

PYTHON=/mnt/nfs/maokao_3/miniconda3/envs/adviz/bin/python
PROJECT_DIR=/mnt/nfs/maokao_3/adversarial-viz-evolution
LOG_DIR=$PROJECT_DIR/logs
EXP1_LOG=$LOG_DIR/exp1_5seed_20260312.log
PID_FILE=$LOG_DIR/current_exp_pid.txt

cd $PROJECT_DIR

echo "[$(date)] === Issue #41 Experiment Runner ==="
echo "[$(date)] Waiting for exp1 seed=456 to complete..."

# Step 1: 等 seed=456 (Run 3/5) 完成
while true; do
    # 檢查是否已有 Run 3 的 Results saved
    RUN3_DONE=$(grep -c "=== Run 4/5" "$EXP1_LOG" 2>/dev/null | tail -1 || echo "0")
    SEED456_SAVED=$(grep -c "exp1_baseline_seed456" "$EXP1_LOG" 2>/dev/null | tail -1 || echo "0")

    if [ "$RUN3_DONE" -gt 0 ] 2>/dev/null || [ "$SEED456_SAVED" -gt 0 ] 2>/dev/null; then
        echo "[$(date)] seed=456 completed! Killing multi-seed process..."
        # 殺掉舊的 5-seed 進程
        pkill -f "run_experiment.py --exp 1 --seeds default" 2>/dev/null || true
        sleep 5
        break
    fi

    # 也檢查進程是否已自己結束
    if ! pgrep -f "run_experiment.py --exp 1 --seeds default" > /dev/null 2>&1; then
        echo "[$(date)] Process already finished."
        break
    fi

    sleep 60
done

echo "[$(date)] === Starting Exp2 experiments ==="

# Step 2: Exp2 with_curriculum × 3 seeds
for SEED in 42 123 456; do
    echo "[$(date)] --- Exp2 with_curriculum seed=$SEED ---"
    $PYTHON experiments/run_experiment.py --exp 2 --variant with_curriculum --seed $SEED \
        >> $LOG_DIR/exp2_with_curriculum.log 2>&1
    echo "[$(date)] Exp2 with_curriculum seed=$SEED done."
done

# Step 3: Exp2 without_curriculum × 3 seeds
for SEED in 42 123 456; do
    echo "[$(date)] --- Exp2 without_curriculum seed=$SEED ---"
    $PYTHON experiments/run_experiment.py --exp 2 --variant without_curriculum --seed $SEED \
        >> $LOG_DIR/exp2_without_curriculum.log 2>&1
    echo "[$(date)] Exp2 without_curriculum seed=$SEED done."
done

echo "[$(date)] === All experiments completed! ==="
echo "[$(date)] Check results in: $PROJECT_DIR/experiments/results/"
