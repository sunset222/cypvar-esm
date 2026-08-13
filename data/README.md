# Data & pre-trained artifacts

This folder is intentionally left empty in the git repository. The training corpus, the in-house measurement dataset, the pre-trained FT-ESM checkpoint, and the pre-extracted embedding pickles are distributed through the accompanying **Google Drive**:

**Download link**: https://drive.google.com/drive/folders/1nM04zHCZn34KiFC3ItuM9occx2SbSil8?usp=drive_link

After downloading, place the four subfolders (`01_training_corpus/`, `02_inhouse_data/`, `03_ftesm_weights/`, `04_embeddings/`) directly under this `data/` directory so that the layout below is reproduced.

## Expected layout

```
data/
├── 01_training_corpus/
│   └── cyp2_family_45pct_cutoff.pkl        # 3,708 CYP2 subfamily missense variants
│                                            # (AlphaMissense, ESM-1v, FoldX pseudo-labels)
│
├── 02_inhouse_data/
│   └── cyp2d6_variant_drug_291pairs.csv    # 9 CYP2D6 haplotypes × 35 drugs (291 pairs)
│                                            # with log-transformed intrinsic clearance
│
├── 03_ftesm_weights/                        # SWA-averaged FT-ESM checkpoint (main model)
│   ├── model.safetensors
│   ├── tokenizer.json
│   └── special_tokens_map.json
│
└── 04_embeddings/                           # Pre-extracted downstream features
    ├── ftesm_variant_embeddings.pkl         # FT-ESM per-allele mean-pooled embeddings
    └── molebert_drug_embeddings.pkl         # MoleBERT per-substrate mean-pooled embeddings
```

## File descriptions

### 01_training_corpus/cyp2_family_45pct_cutoff.pkl (~17 MB)

Pickled pandas DataFrame (3,708 × 20) with single-missense variants from the five CYP2 subfamily paralogs (CYP2B6, CYP2C8, CYP2E1, CYP2S1, CYP2D6) at ≥45 % sequence identity to CYP2D6. Key columns: `Gene`, `Sequence`, `wt_seq`, `mut_position`, `am_score` (AlphaMissense), `esm1v_score` (ESM-1v log-likelihood difference), `foldx_score` (FoldX ΔΔG). Consumed by `ftesm/train_3task_cwcl.py` via `--data_file`.

### 02_inhouse_data/cyp2d6_variant_drug_291pairs.csv (~310 KB)

Table of the 291 in-house variant–drug intrinsic clearance measurements. Nine CYP2D6 haplotypes (\*1, \*2, \*9, \*10, \*14, \*17, \*21, \*39, \*49) were expressed in 293FT cells with POR and CYB5A co-expression, and intrinsic clearance was quantified by LC–MS/MS for each of 35 substrates (see the Materials and methods section of the paper).

### 03_ftesm_weights/ (~1.3 GB)

SWA-averaged FT-ESM checkpoint used throughout the paper. Base architecture is `Synthyra/ESMplusplus_small` (ESMC 300M) with LoRA adapters (r = 16) on the last five transformer layers plus projection layers, three regression heads, and the CWCL side network. Load with:

```python
from transformers import AutoModelForMaskedLM
from peft import LoraConfig, get_peft_model
from safetensors.torch import load_file

esm = AutoModelForMaskedLM.from_pretrained(
    'Synthyra/ESMplusplus_small', trust_remote_code=True
)
targets = [f'{i}.{m}' for i in range(30) if i > 24
           for m in ['attn.layernorm_qkv.1','attn.out_proj','ffn.1','ffn.3']]
lora = get_peft_model(esm, LoraConfig(r=16, lora_alpha=16, bias='none',
                                       target_modules=targets))
# then instantiate the ftesm.model_ftesm.CYPVarAM wrapper and:
model.load_state_dict(load_file('data/03_ftesm_weights/model.safetensors'), strict=True)
```

### 04_embeddings/ftesm_variant_embeddings.pkl (~17 MB)

Pickled dictionary keyed by CYP2D6 haplotype (e.g., `'*1'`, `'*10'`), each value being a NumPy array of per-residue FT-ESM embeddings (300-dim). Extracted from the SWA checkpoint above and mean-pooled during downstream training to obtain a 300-dim allele feature.

### 04_embeddings/molebert_drug_embeddings.pkl (~1 MB)

Pickled dictionary keyed by substrate name (35 drugs), each value being a NumPy array of per-atom MoleBERT embeddings. Mean-pooled during downstream training to obtain a 300-dim drug feature.

## Sanity check

After extraction the total size should be approximately:

| Subfolder | Size |
|:---|---:|
| `01_training_corpus/` | ~17 MB |
| `02_inhouse_data/` | ~310 KB |
| `03_ftesm_weights/` | ~1.3 GB |
| `04_embeddings/` | ~19 MB |
| **Total** | **~1.32 GB** |

## Notes

- The pre-trained ESM3 base weights and the MoleBERT base weights are **not** redistributed here; both are loaded from their original HuggingFace repositories at runtime by the training scripts.
