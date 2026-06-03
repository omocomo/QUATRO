#!/bin/bash
set -x

# ============================================================
# Configuration - edit only these values
# ============================================================

EXP_NAME="qwen2_5-1_5b_math_gSpo_org_clip_inlo1_ro8"
CHECKPOINT_PATH="checkpoints/Qwen2_5_grpo_math_h200/qwen2_5-1_5b_math_gSpo_org_clip_inlo1_ro8/best_checkpoint/actor"
BASE_MODEL="Qwen/Qwen2.5-Math-1.5B"
WORLD_SIZE=2
DATA_DIR="/home/work/LLM-PO/data"
DATASETS="math math500 amc23 aime24 aime25 minervamath olympiadbench"
NUM_SAMPLES=256
KS="1 5 10 20 50"
TEMPERATURE=1.0
TOP_P=0.7
MAX_TOKENS=1024
TENSOR_PARALLEL_SIZE=1  # vLLM tensor parallel size (number of GPUs)
BATCH_SIZE=512  # Generation batch size (None = automatic)
MAX_NUM_SEQS=256  # Maximum concurrent sequences for vLLM engine
RAY_CPUS=16

# Skip options (true/false)
SKIP_CONVERT=true  # Skip FSDP -> HuggingFace conversion
SKIP_GEN=false     # Skip generation

# ============================================================
# Execution - do not modify below unless you know what you're doing
# ============================================================

# Create output directories
mkdir -p "generations/${EXP_NAME}"
mkdir -p "eval_results"

# Build command
CMD="python3 verl/trainer/eval.py \
    --exp_name ${EXP_NAME} \
    --checkpoint_path ${CHECKPOINT_PATH} \
    --base_model ${BASE_MODEL} \
    --world_size ${WORLD_SIZE} \
    --datasets ${DATASETS} \
    --data_dir ${DATA_DIR} \
    --num_samples ${NUM_SAMPLES} \
    --ks ${KS} \
    --temperature ${TEMPERATURE} \
    --top_p ${TOP_P} \
    --max_tokens ${MAX_TOKENS} \
    --tensor_parallel_size ${TENSOR_PARALLEL_SIZE} \
    --ray_cpus ${RAY_CPUS}"

# Add skip flags
if [ "$SKIP_CONVERT" = true ]; then
    CMD="$CMD --skip_convert"
fi

if [ "$SKIP_GEN" = true ]; then
    CMD="$CMD --skip_generation"
fi

# Run evaluation
echo "Running command: $CMD"
$CMD > './eval_log/1113_eval_gSpo.log' 2>&1

echo "Evaluation complete. Results saved to eval_results/${EXP_NAME}_results.json"