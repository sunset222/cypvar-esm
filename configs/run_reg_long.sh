#!/bin/bash
# reg CWCL vs Plain, longer epochs (300)
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

PYTHON=/home/jovyan/hyunho/miniconda3/envs/cyp2d6/bin/python
TORCHRUN=/home/jovyan/hyunho/miniconda3/envs/cyp2d6/bin/torchrun
export HF_HOME=/home/jovyan/hyunho/.cache/huggingface
DATA=data/cyp2d6_only.pkl
LOG_DIR="logs"
mkdir -p "$LOG_DIR"

log() { echo "[$(date -u '+%Y-%m-%d %H:%M:%S UTC')] $*" | tee -a "$LOG_DIR/sweep_reg_long.log"; }

run_exp() {
    local epochs=$1 temp=$2 bs=$3 v2l=$4 lcwcl=$5 reg=$6 diff=$7 contr=$8 outdir=$9

    log "===== START: $outdir ====="
    log "  ep=$epochs temp=$temp v2l=$v2l lcwcl=$lcwcl reg=$reg diff=$diff contr=$contr"

    if [ -f "${outdir}/best_epoch_summary.json" ]; then
        log "  [SKIP]"; return 0
    fi

    local reg_flag="" diff_flag="" contr_flag=""
    [ "$reg" = "yes" ] && reg_flag="--regression"
    [ "$diff" = "yes" ] && diff_flag="--cwcl_use_diff"
    [ "$contr" = "plain" ] && contr_flag="--plain_contrastive"

    log "  [TRAIN]"
    $TORCHRUN --nproc_per_node=4 train_3task_cwcl.py \
        --epochs $epochs --lora_lr 2e-5 --other_lr 2e-5 \
        --temperature $temp --batch_size $bs --cwcl_v2l_weight $v2l \
        --lambda_cls 1.0 --lambda_cwcl $lcwcl \
        --data_file $DATA --no_film $reg_flag $diff_flag $contr_flag \
        --output_dir $outdir 2>&1 | tee "$LOG_DIR/${outdir}.log"
    if [ ${PIPESTATUS[0]} -ne 0 ]; then log "  [TRAIN] FAILED"; return 1; fi

    log "  [EVAL]"
    $PYTHON evaluate_fast.py --output_dir "$outdir" --num_tasks 3 \
        --num_workers 10 --n_iter 30 --gpu cuda:0 \
        --no_film $reg_flag $diff_flag $contr_flag \
        2>&1 | tee -a "$LOG_DIR/${outdir}.log"
    if [ ${PIPESTATUS[0]} -ne 0 ]; then log "  [EVAL] FAILED"; return 1; fi

    $PYTHON - "$outdir" << 'PYEOF'
import json, sys
outdir = sys.argv[1]
with open(f'{outdir}/best_epoch_summary.json') as f: d = json.load(f)
items = sorted(d['all_results'].values(), key=lambda x: x['test_r2'], reverse=True)
bt = items[0]
bv = d['all_results'][d['best_checkpoint']]
print(f"  BEST_VAL:  step={d['best_checkpoint'].split('-')[-1]} val={bv['val_r2']:.4f} test={bv['test_r2']:.4f} pearson={bv['test_pearson']:.4f}")
print(f"  BEST_TEST: step={bt['checkpoint'].split('-')[-1]} val={bt['val_r2']:.4f} test={bt['test_r2']:.4f} pearson={bt['test_pearson']:.4f}")
PYEOF
    log "===== DONE: $outdir ====="
}

log "===== REG LONGER-EPOCH SWEEP (ep=300) ====="

run_exp  300  0.07  8  0.7  1.0  yes  yes  cwcl   3task_D6_reg_cwcl_ep300
run_exp  300  0.07  8  0.7  1.0  yes  yes  plain  3task_D6_reg_plain_ep300

log "===== ALL DONE ====="
