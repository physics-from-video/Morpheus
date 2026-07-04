#!/bin/bash
# Generates one Wan2.1 video. No scheduler or GPU-count assumptions: GPU visibility
# is auto-detected (CUDA_VISIBLE_DEVICES -> SLURM_* -> nvidia-smi fallback) and the
# launch switches between single-GPU (CPU-offloaded T5) and multi-GPU (FSDP +
# Ulysses sequence parallelism) automatically via torchrun.
#
# Required env vars: CONFIG_FILE, SEED, PROMPT_PATH, OUTPUT_PATH, REPO_ROOT
#   (REPO_ROOT is the Morpheus repo root, used to resolve prompts/reference_images/...)
# Optional: COND_NUM_FRAMES, WAN_REPO_DIR (default ./Wan2.1), WAN_WEIGHTS_DIR
#   (default ./weights), WAN_ENV_PREFIX (conda env to activate; if unset, assumes
#   the caller already activated one), HF_CACHE_DIR, NUM_GPUS (override auto-detect)

set -e

WAN_REPO_DIR="${WAN_REPO_DIR:-./Wan2.1}"
WAN_WEIGHTS_DIR="${WAN_WEIGHTS_DIR:-./weights}"

if [ -n "$WAN_ENV_PREFIX" ]; then
    source activate "$WAN_ENV_PREFIX"
    HF_CACHE_DIR="${HF_CACHE_DIR:-$WAN_ENV_PREFIX/.cache/huggingface}"
fi
HF_CACHE_DIR="${HF_CACHE_DIR:-./.cache/huggingface}"
export HF_HOME="$HF_CACHE_DIR"

cd "$WAN_REPO_DIR"

# --- GPU auto-detection: CUDA_VISIBLE_DEVICES -> SLURM_* -> nvidia-smi fallback ---
if [ -n "$CUDA_VISIBLE_DEVICES" ]; then
    : # already set by the caller/scheduler; use as-is
elif [ -n "$SLURM_VISIBLE_DEVICES" ]; then
    export CUDA_VISIBLE_DEVICES="$SLURM_VISIBLE_DEVICES"
elif [ -n "$SLURM_JOB_GPUS" ]; then
    normalized=$(echo "$SLURM_JOB_GPUS" \
        | sed -E 's/gpu\[([^\]]+)\]/\1/' \
        | sed -E 's/([0-9]+)-([0-9]+)/\1,\2/')
    if echo "$normalized" | grep -qE '^[0-9]+-[0-9]+$'; then
        start=$(echo "$normalized" | cut -d- -f1)
        end=$(echo "$normalized" | cut -d- -f2)
        list=""
        for i in $(seq "$start" "$end"); do
            if [ -z "$list" ]; then list="$i"; else list="$list,$i"; fi
        done
        export CUDA_VISIBLE_DEVICES="$list"
    else
        export CUDA_VISIBLE_DEVICES="$normalized"
    fi
elif [ -n "$SLURM_GPUS_ON_NODE" ]; then
    n="$SLURM_GPUS_ON_NODE"
    list=""
    for i in $(seq 0 $((n-1))); do
        if [ -z "$list" ]; then list="$i"; else list="$list,$i"; fi
    done
    export CUDA_VISIBLE_DEVICES="$list"
elif command -v nvidia-smi >/dev/null 2>&1; then
    count=$(nvidia-smi --query-gpu=index --format=csv,noheader 2>/dev/null | wc -l | tr -d ' ')
    if [ "$count" -gt 0 ]; then
        list=""
        for i in $(seq 0 $((count-1))); do
            if [ -z "$list" ]; then list="$i"; else list="$list,$i"; fi
        done
        export CUDA_VISIBLE_DEVICES="$list"
    fi
fi

if [ -n "$NUM_GPUS" ]; then
    : # explicit override
elif [ -n "$CUDA_VISIBLE_DEVICES" ]; then
    NUM_GPUS=$(( $(echo "$CUDA_VISIBLE_DEVICES" | awk -F',' '{print NF}') ))
else
    NUM_GPUS=1
fi
echo "NUM_GPUS: $NUM_GPUS"
echo "CUDA_VISIBLE_DEVICES: $CUDA_VISIBLE_DEVICES"

# Unique master port so concurrent jobs on the same node don't collide.
MASTER_PORT=$((29500 + ${SLURM_JOB_ID:-$$} % 1000))
export MASTER_PORT

SIZE=$(jq -r '.size' "$CONFIG_FILE")
CKPT=$(jq -r '.checkpoint' "$CONFIG_FILE")
CHECKPOINT_BASE="${WAN_WEIGHTS_DIR}/${CKPT}"

if [ -n "$COND_NUM_FRAMES" ]; then
    NUM_CONDITIONAL_FRAMES=$COND_NUM_FRAMES
    INPUT_FILE="${PROMPT_PATH}"

    # Extract category name from prompt path
    if [[ "${PROMPT_PATH}" == *"_cosmos_transfered"* ]]; then
        # For cosmos_transfered structure: /prompts/enhanced_cosmos_transfered/falling_ball/baseball_video_0.txt
        EXPERIMENT_NAME=$(echo "${PROMPT_PATH}" | sed -E 's|.*_cosmos_transfered/([^/]+)/.*|\1|')
        CATEGORY="${EXPERIMENT_NAME}"

        FILENAME=$(basename "${PROMPT_PATH}" .txt)
        SUBCATEGORY=$(echo "${FILENAME}" | sed -E 's|_video_[0-9]+$||')
        VIDEO_ID=$(echo "${FILENAME}" | sed -E 's|.*_video_([0-9]+)$|\1|')

        if [[ "${EXPERIMENT_NAME}" == "falling_ball" ]]; then
            VIDEO_SUFFIX="_fps30"
        elif [[ "${EXPERIMENT_NAME}" == "projectile" ]]; then
            VIDEO_SUFFIX="_fps30_cropped"
        elif [[ "${EXPERIMENT_NAME}" == "rolling_full_can" ]] || [[ "${EXPERIMENT_NAME}" == "sliding_book" ]]; then
            VIDEO_SUFFIX=""
        else
            VIDEO_SUFFIX="_fps30"  # default fallback
        fi

        INPUT_PATH="${REPO_ROOT}/prompts/referenced_images_cosmos_transfered/${EXPERIMENT_NAME}/${SUBCATEGORY}/video_${VIDEO_ID}${VIDEO_SUFFIX}/${NUM_CONDITIONAL_FRAMES}_frames_video.mp4"
    else
        # For regular structure: /prompts/enhanced/spring.txt -> spring
        CATEGORY=$(basename "${PROMPT_PATH}" .txt)
        INPUT_PATH="${REPO_ROOT}/prompts/reference_images/${CATEGORY}/video_0/${NUM_CONDITIONAL_FRAMES}_frames_video.mp4"
    fi
    # Special case for holonomic_pendulum (only exists in regular structure, not cosmos_transfered)
    if [ "$CATEGORY" == "holonomic_pendulum" ] && [[ "${PROMPT_PATH}" != *"_cosmos_transfered"* ]]; then
        INPUT_PATH="${REPO_ROOT}/prompts/reference_images/${CATEGORY}/video_5/${NUM_CONDITIONAL_FRAMES}_frames_video.mp4"
    fi
else
    NUM_CONDITIONAL_FRAMES=1
fi

if [ "$NUM_CONDITIONAL_FRAMES" -eq 1 ]; then
    echo "Running WAN with single frame conditioning"
    TASK="i2v-14B"
    CHECKPOINT_DIR="${CHECKPOINT_BASE}/Wan2.1-I2V-14B-720P"
    CONDITIONING_TYPE="single-frame"
fi

if [ "$NUM_CONDITIONAL_FRAMES" -gt 1 ]; then
    echo "Running WAN with keyframe interpolation"
    TASK="flf2v-14B"
    CHECKPOINT_DIR="${CHECKPOINT_BASE}/Wan2.1-FLF2V-14B-720P"
    CONDITIONING_TYPE="keyframe-interpolation"
fi

if [[ "${INPUT_FILE}" == *"plain"* ]]; then
    DISABLE_PROMPT_REFINER="disable_prompt_refiner"
fi

if [[ "${INPUT_FILE}" == *"enhanced"* ]]; then
    echo "Original enhanced INPUT_FILE: $INPUT_FILE"
    # Ignore the enhanced prompts and use the internal Qwen upsampler instead;
    # automatically resolve the corresponding plain-prompt file.
    if [[ "${INPUT_FILE}" == *"enhanced_cosmos_transfered"* ]]; then
        RELATIVE_PATH="${INPUT_FILE#*/prompts/enhanced_cosmos_transfered/}"
        INPUT_FILE="${REPO_ROOT}/prompts/plain_cosmos_transfered/${RELATIVE_PATH}"
    else
        INPUT_FILE="${REPO_ROOT}/prompts/plain/${CATEGORY}.txt"
    fi
    echo "Converted to plain INPUT_FILE: $INPUT_FILE"
fi

echo "Running WAN with config:"
echo "TASK: $TASK"
echo "SIZE: $SIZE"
echo "CHECKPOINT_DIR: $CHECKPOINT_DIR"
echo "INPUT_FILE: $INPUT_FILE"
echo "OUTPUT_PATH: $OUTPUT_PATH"
echo "SEED: $SEED"
echo "CONDITIONING_TYPE: $CONDITIONING_TYPE"
echo "DISABLE_PROMPT_REFINER: $DISABLE_PROMPT_REFINER"

mkdir -p "${OUTPUT_PATH}"

# Distributed strategy: single GPU offloads T5 to CPU; multi-GPU uses FSDP + Ulysses.
if [ "$NUM_GPUS" -eq 1 ]; then
    DISTRIBUTED_FLAGS="--t5_cpu --offload_model True"
    echo "Single GPU mode: offloading T5 to CPU and using model offloading"
else
    DISTRIBUTED_FLAGS="--dit_fsdp --t5_fsdp --ulysses_size $NUM_GPUS"
    echo "Multi-GPU mode: using FSDP and Ulysses sequence parallelism"
fi

if [ -n "$DISABLE_PROMPT_REFINER" ]; then
    echo "Running WAN with prompt refiner disabled"
    torchrun --nproc_per_node=$NUM_GPUS --master_port=$MASTER_PORT generate_custom.py \
        --task "$TASK" \
        --size "$SIZE" \
        --ckpt_dir "$CHECKPOINT_DIR" \
        --base_seed "$SEED" \
        --save_file "${OUTPUT_PATH}/$(basename "${OUTPUT_PATH}")_seed_${SEED}.mp4" \
        --input_file "$INPUT_FILE" \
        --conditioning_type "$CONDITIONING_TYPE" \
        $DISTRIBUTED_FLAGS
else
    echo "Running WAN with prompt refiner enabled - using Qwen prompt extend"
    torchrun --nproc_per_node=$NUM_GPUS --master_port=$MASTER_PORT generate_custom.py \
        --task "$TASK" \
        --size "$SIZE" \
        --ckpt_dir "$CHECKPOINT_DIR" \
        --use_prompt_extend \
        --prompt_extend_method "local_qwen" \
        --prompt_extend_model "${CHECKPOINT_BASE}/Qwen2.5-VL-7B-Instruct" \
        --base_seed "$SEED" \
        --save_file "${OUTPUT_PATH}/$(basename "${OUTPUT_PATH}")_seed_${SEED}.mp4" \
        --input_file "$INPUT_FILE" \
        --conditioning_type "$CONDITIONING_TYPE" \
        $DISTRIBUTED_FLAGS
fi
