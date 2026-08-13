# CYP2D6 Variant–Drug Metabolic Activity Prediction via Fine-tuned Protein Language Modelling

Code accompanying the paper "Predicting CYP2D6 variant–drug metabolic activity through experimental profiling and contrastive protein language modelling"

This repository provides the fine-tuning pipeline for the CYP2D6-adapted ESM3 encoder (**FT-ESM**) and the downstream variant–drug regression pipeline (XGBoost) used in the paper. The CYP2 subfamily fine-tuning corpus, the in-house CYP2D6 variant–drug measurement dataset, the pre-trained FT-ESM checkpoint, and the pre-extracted FT-ESM and MoleBERT embedding pickles are distributed separately through the accompanying Google Drive (see `data/README.md`).

---

## Repository layout

```
CYP2D6-FTESM/
├── ftesm/                       # Fine-tuning of the ESM3 protein language model
│   ├── model_ftesm.py           # LoRA + FiLM + CWCL model definition
│   ├── train_3task_cwcl.py      # Main training entry (3-target regression + CWCL, DDP)
│   ├── esmfinetune_3labels.py   # Dataset / collator classes used by training
│   └── training_utils.py        # Seeding + LR-scheduler helpers
│
├── downstream/                  # Variant–drug regression pipeline (XGBoost)
│   └── train_xgb.py             # XGB training driver, --protocol {nested_cv|loao}
│                                 #   (BayesOpt on first outer's inner CV,
│                                 #    inner-ensemble outer prediction)
│
├── configs/
│   ├── run_ftesm_paper.sh       # ESM3 fine-tuning launcher (paper's exact command)
│   └── run_downstream_xgb.sh    # Downstream XGB nested-CV + LOAO launcher
│
├── data/                        # (Not tracked in git) — see data/README.md
│
├── requirements.txt
├── LICENSE
└── README.md
```

---

## External resources (Google Drive)

The following are hosted on Google Drive because of size:

1. **CYP2 subfamily fine-tuning corpus** — 3,708 missense variants across CYP2B6, CYP2C8, CYP2E1, CYP2S1, and CYP2D6, with AlphaMissense, ESM-1v log-likelihood, and FoldX ΔΔG labels.
2. **In-house CYP2D6 variant–drug dataset** — nine haplotypes × 35 drugs (291 pairs) with intrinsic clearance labels.
3. **Pre-trained FT-ESM checkpoint** — SWA-averaged encoder used throughout the paper.
4. **FT-ESM variant embedding pickle** — pre-extracted per-allele embeddings.
5. **MoleBERT drug embedding pickle** — pre-extracted per-substrate embeddings.

Download link and folder layout are described in [`data/README.md`](data/README.md).

---

## Installation

Tested with Python 3.11 on Linux (CUDA 11.8, 4 × NVIDIA A100-40GB).

```bash
git clone https://github.com/sunset222/cypvar-esm.git
cd cypvar-esm
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

---

## Fine-tuning and downstream task training

### 1. Fine-tune ESM3 on the CYP2 subfamily variants

The training command used in the paper is wrapped in `configs/run_ftesm_paper.sh`:

```bash
bash configs/run_ftesm_paper.sh
```

Equivalent explicit command (global batch size 32 = 8 per GPU × 4 GPUs, FiLM enabled, 200 epochs on all 3,708 CYP2 subfamily variants):

```bash
cd ftesm
torchrun --nproc_per_node=4 train_3task_cwcl.py \
    --epochs 200 --lora_lr 2e-5 --other_lr 2e-5 \
    --temperature 0.05 --batch_size 8 --cwcl_v2l_weight 0.7 \
    --lambda_cls 1.0 --lambda_cwcl 1.0 \
    --full_data --regression --cwcl_use_diff \
    --lora_r 16 --lora_min_layer 24 \
    --data_file ../data/01_training_corpus/cyp2_family_45pct_cutoff.pkl \
    --output_dir ../runs/ftesm_paper
```

Ablation variants (Reg-only, CWCL-only) use the same command with `--lambda_cwcl 0.0` or `--lambda_cls 0.0`.

### 2. Train the downstream XGBoost regressor

`downstream/train_xgb.py` runs the paper's downstream nested-CV pipeline: XGB with per-outer inner-model ensembling and BayesOpt hyperparameters (fit once on the first outer fold's inner splits, reused across all outer folds). Two evaluation protocols are supported via `--protocol`:

```bash
# 10-fold stratified nested CV (paper's internal table)
python downstream/train_xgb.py --protocol nested_cv \
    --pairs_csv   data/02_inhouse_data/cyp2d6_variant_drug_291pairs.csv \
    --protein_pkl data/04_embeddings/ftesm_variant_embeddings.pkl \
    --drug_pkl    data/04_embeddings/molebert_drug_embeddings.pkl \
    --out_dir     runs/downstream_xgb_nested_cv

# Protein leave-one-allele-out (LOAO): 8 outer x 7 inner
python downstream/train_xgb.py --protocol loao \
    --pairs_csv   data/02_inhouse_data/cyp2d6_variant_drug_291pairs.csv \
    --protein_pkl data/04_embeddings/ftesm_variant_embeddings.pkl \
    --drug_pkl    data/04_embeddings/molebert_drug_embeddings.pkl \
    --out_dir     runs/downstream_xgb_loao
```

The wrapper `configs/run_downstream_xgb.sh` runs both protocols back-to-back with the default paths.

---

## Citation

Please cite the accompanying paper if you use this code:

```bibtex
@article{kim2026cypvar,
  title   = {Predicting {CYP2D6} variant--drug metabolic activity through
             experimental profiling and contrastive protein language modelling},
  author  = {Kim, Hyunho and Ryu, Chang Seon and Na, Yeabean and Yoo, Sunyong
             and Cho, Hyunki and Jeong, Hee-Jin and Lee, Seon-Min and
             Kim, Jong-Hwan and Kang, Myung-Gyun},
  journal = {Journal of Cheminformatics},
  year    = {2026},
  note    = {Code archive: \url{https://doi.org/10.5281/zenodo.17247472}}
}
```

Plain-text form:

> Kim H, Ryu CS, Na Y, Yoo S, Cho H, Jeong H-J, Lee S-M, Kim J-H, Kang M-G.
> Predicting CYP2D6 variant–drug metabolic activity through experimental
> profiling and contrastive protein language modelling.
> *Journal of Cheminformatics*, 2026.
> Code: https://github.com/sunset222/cypvar-esm
> DOI: https://doi.org/10.5281/zenodo.17247472

---

## License

Released under the MIT License. See [LICENSE](LICENSE).
