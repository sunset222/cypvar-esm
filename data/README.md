# Data & pre-trained artifacts

This folder is intentionally left empty in the git repository. Data and pre-trained model weights are distributed through the accompanying **Google Drive**:

**Download link**: `<INSERT GOOGLE DRIVE URL HERE>`

After downloading, unpack the archive into this directory so that the layout below is reproduced.

## Expected layout

```
data/
├── cyp2_family_45pct_cutoff.pkl                    # 3,708 CYP2 subfamily missense variants
│                                                    # (AM, ESM-1v, FoldX pseudo-labels)
├── CYP2D6_experimental_291_pairs.csv                # In-house variant–drug intrinsic clearance
├── cyp2d6_external_Fukunaga.csv                     # External test set (Fukunaga et al.)
├── MoleBERT_Substrate_35drugs.pkl                   # Pre-extracted drug embeddings
├── MoleBERT_Substrate_external.pkl                  # Drug embeddings for external substrates
├── 3QM4.pdb                                         # CYP2D6 crystal structure (chain A)
├── pharmgkb_variant_annotation_July2026.csv         # PharmGKB clinical annotations
└── models/
    ├── ftesm_swa5/                                  # SWA-averaged FT-ESM checkpoint (main model)
    │   ├── model.safetensors
    │   ├── config.json
    │   └── tokenizer files
    ├── original_esm_features.pkl                    # Baseline (frozen ESM3) features for
    │                                                # ablation / comparison
    └── ftesm_features.pkl                           # FT-ESM features used for downstream training
```

## Notes

- **CYP2 family fine-tuning corpus**: The three pseudo-labels (AlphaMissense, ESM-1v, FoldX) are computed as described in Supplementary Methods S1. The pickled DataFrame includes the columns `Gene`, `Sequence`, `wt_seq`, `variant`, `am_score`, `esm_score`, `esm1v_score`, `foldx_score`.
- **Experimental dataset**: 9 CYP2D6 haplotypes × 35 drugs = 291 variant–drug pairs, measured by LC–MS/MS in 293FT cells with POR and CYB5A co-expression (see the Materials and Methods section of the paper).
- **FT-ESM checkpoint**: The pre-trained weights are the SWA-averaged model after 200 training epochs on the CYP2 corpus. Load with `transformers.AutoModelForMaskedLM.from_pretrained('data/models/ftesm_swa5', trust_remote_code=True)` after applying the LoRA adapters via `peft.get_peft_model`.
- **PharmGKB annotations** are subject to the PharmGKB terms of use; download directly from https://www.pharmgkb.org for redistribution.

## Sanity check

After extraction the total size should be approximately:

| Item | Size |
|:---|---:|
| CYP2 family corpus | ~40 MB |
| Experimental clearance CSV | <1 MB |
| External CSV | <1 MB |
| MoleBERT drug pkls | ~10 MB |
| PDB 3QM4 | <1 MB |
| PharmGKB CSV | ~5 MB |
| FT-ESM SWA checkpoint | ~1.3 GB |
| Feature pickles | ~50 MB |
| **Total** | **~1.5 GB** |
