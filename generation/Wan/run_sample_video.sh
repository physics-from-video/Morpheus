#!/bin/bash
# Generates Wan2.1 videos for the Morpheus benchmark prompt set: loops
# prompt-type x experiment x seed, calling scripts/generate_video.sh once per video.
# No scheduler is required, and none is assumed.
#
# Usage: run_sample_video.sh [--cond_num_frames <N>]
#
# Optional env vars:
#   OUTPUT_ROOT  Where generated videos land. Default: ./generated_videos
#   JOBID        If set, each generate_video.sh call is wrapped in
#                `srun --jobid=$JOBID --overlap` — use this when you already hold an
#                interactive SLURM allocation (e.g. from `salloc`) and want videos
#                dispatched onto it. Unset: runs directly (bare metal, or already
#                inside a GPU node/shell).
#   WAN_REPO_DIR, WAN_WEIGHTS_DIR, WAN_ENV_PREFIX, HF_CACHE_DIR, NUM_GPUS
#                Forwarded to scripts/generate_video.sh if exported — see its header.

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
CONFIG_FILE="$SCRIPT_DIR/config.json"

COND_NUM_FRAMES=""
while [[ $# -gt 0 ]]; do
    case $1 in
        --cond_num_frames)
            COND_NUM_FRAMES="$2"
            shift 2
            ;;
        *)
            echo "Unknown parameter: $1"
            exit 1
            ;;
    esac
done

SEED=40  # seeds the seed list itself, for reproducibility
SEED_LIST=($(shuf --input-range=1-10000 --random-source=<(openssl enc -aes-256-ctr -pass pass:"$SEED" -nosalt </dev/zero 2>/dev/null) -n 3))

PROMPT_TYPES=("enhanced" "plain")
EXPERIMENTS=("falling_apple" "falling_ball" "falling_marker" "falling_tape" "projectile" "collision_big_hits_small" "collision_equal" "collision_small_hits_big" "rolling_empty_can" "rolling_full_can" "rolling_orange" "sliding_book")

OUTPUT_ROOT="${OUTPUT_ROOT:-$SCRIPT_DIR/generated_videos}"

RUN_PREFIX=()
if [ -n "$JOBID" ]; then
    RUN_PREFIX=(srun --jobid="$JOBID" --overlap)
fi

for PROMPT_TYPE in "${PROMPT_TYPES[@]}"; do
    for EXPERIMENT in "${EXPERIMENTS[@]}"; do
        OUTPUT_PATH="$OUTPUT_ROOT"
        if [ -n "$COND_NUM_FRAMES" ] && [ "$COND_NUM_FRAMES" -gt 1 ]; then
            OUTPUT_PATH="${OUTPUT_PATH}/keyframe_interpolation/Wan/${EXPERIMENT}_prompt_${PROMPT_TYPE}"
        elif [ -n "$COND_NUM_FRAMES" ] && [ "$COND_NUM_FRAMES" -eq 1 ]; then
            OUTPUT_PATH="${OUTPUT_PATH}/single_frame_conditioning/Wan/${EXPERIMENT}_prompt_${PROMPT_TYPE}_num_frames_conditioned_${COND_NUM_FRAMES}"
        fi

        for SEED in "${SEED_LIST[@]}"; do
            PROMPT_PATH="$REPO_ROOT/prompts/${PROMPT_TYPE}/${EXPERIMENT}.txt"
            VIDEO_FILENAME="$(basename "${OUTPUT_PATH}")_seed_${SEED}.mp4"
            VIDEO_PATH="${OUTPUT_PATH}/${VIDEO_FILENAME}"

            if [ -f "$VIDEO_PATH" ]; then
                echo "Skipping: video already exists: ${VIDEO_PATH}"
                continue
            fi

            echo "Generating: ${EXPERIMENT} (${PROMPT_TYPE}, seed ${SEED}) -> ${OUTPUT_PATH}"
            mkdir -p "$OUTPUT_PATH"
            "${RUN_PREFIX[@]}" env \
                CONFIG_FILE="$CONFIG_FILE" \
                SEED="$SEED" \
                PROMPT_PATH="$PROMPT_PATH" \
                OUTPUT_PATH="$OUTPUT_PATH" \
                REPO_ROOT="$REPO_ROOT" \
                COND_NUM_FRAMES="$COND_NUM_FRAMES" \
                bash "$SCRIPT_DIR/scripts/generate_video.sh"
        done
    done
done
