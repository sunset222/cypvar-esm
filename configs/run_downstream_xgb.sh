#!/bin/bash
# =============================================================================
# Downstream XGBoost regression on FT-ESM + MoleBERT features
# Runs both evaluation protocols reported in the paper:
#   1. 10-fold stratified nested CV  (internal table)
#   2. Protein leave-one-allele-out (LOAO)
# =============================================================================
set -e

PAIRS=data/02_inhouse_data/cyp2d6_variant_drug_291pairs.csv
PROT=data/04_embeddings/ftesm_variant_embeddings.pkl
DRUG=data/04_embeddings/molebert_drug_embeddings.pkl

# 1. Nested CV (10 outer x 9 inner)
python downstream/train_xgb.py --protocol nested_cv \
    --pairs_csv   $PAIRS \
    --protein_pkl $PROT \
    --drug_pkl    $DRUG \
    --out_dir     runs/downstream_xgb_nested_cv

# 2. Protein LOAO (8 outer x 7 inner)
python downstream/train_xgb.py --protocol loao \
    --pairs_csv   $PAIRS \
    --protein_pkl $PROT \
    --drug_pkl    $DRUG \
    --out_dir     runs/downstream_xgb_loao
