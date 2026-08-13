#!/bin/bash
# =============================================================================
# FT-ESM training config used in the paper
# Matches training run: 3task_FAM_reg_full_ep200
# =============================================================================
# Global batch size 32 = 8 per GPU * 4 GPUs (DDP)
# Training corpus: 3,708 CYP2 subfamily missense variants
# FiLM enabled, CWCL uses (variant - WT) diff vector
# 200 epochs, full data (no internal val split)
# =============================================================================
set -e
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

DATA=data/01_training_corpus/cyp2_family_45pct_cutoff.pkl
OUTDIR=runs/ftesm_paper

cd ftesm
torchrun --nproc_per_node=4 train_3task_cwcl.py \
    --epochs 200 \
    --lora_lr 2e-5 --other_lr 2e-5 \
    --temperature 0.05 \
    --batch_size 8 \
    --cwcl_v2l_weight 0.7 \
    --lambda_cls 1.0 --lambda_cwcl 1.0 \
    --full_data \
    --regression \
    --cwcl_use_diff \
    --lora_r 16 --lora_min_layer 24 \
    --data_file ../$DATA \
    --output_dir ../$OUTDIR

# Ablation runs (optional): identical config, only lambda weights differ
# Reg-only:   --lambda_cwcl 0.0
# CWCL-only:  --lambda_cls  0.0
