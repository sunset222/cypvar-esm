"""
train_3task_cwcl.py
  Tasks: am_score, esm1v_score, foldx_score
  - 4 GPU DDP, no grad_accum
  - Optional 10% val split (--full_data to skip)
"""
import os, argparse

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs',          type=int,   default=60)
    parser.add_argument('--lora_lr',         type=float, default=2e-5)
    parser.add_argument('--other_lr',        type=float, default=2e-5)
    parser.add_argument('--temperature',     type=float, default=0.07)
    parser.add_argument('--batch_size',      type=int,   default=32)
    parser.add_argument('--cwcl_v2l_weight', type=float, default=0.5)
    parser.add_argument('--lambda_cls',      type=float, default=1.0)
    parser.add_argument('--lambda_cwcl',     type=float, default=1.0)
    parser.add_argument('--full_data',       action='store_true', help='Train on all data (no val split)')
    parser.add_argument('--regression',      action='store_true', help='Use regression head instead of classification')
    parser.add_argument('--no_film',         action='store_true', help='Disable FiLM conditioning (use LayerNorm only)')
    parser.add_argument('--cwcl_use_diff',   action='store_true', help='Use diff_emb (var-wt) in CWCL instead of var_pooled')
    parser.add_argument('--cwcl_raw_label_sim', action='store_true', help='Use raw normalized labels for CWCL weights')
    parser.add_argument('--plain_contrastive', action='store_true', help='Use plain InfoNCE instead of CWCL')
    parser.add_argument('--lora_r',         type=int, default=16, help='LoRA rank')
    parser.add_argument('--lora_min_layer', type=int, default=24, help='LoRA applied to layers > min_layer')
    parser.add_argument('--no_proj',         action='store_true', help='Skip 960->300 proj_ffn (use raw ESM hidden, hidden_size=960)')
    parser.add_argument('--data_file',       type=str, default='data/uniprot_cyp_variant_protvar_extra.pkl')
    parser.add_argument('--output_dir',      type=str,   required=True)
    args = parser.parse_args()

    import torch, pickle
    import numpy as np
    from transformers import AutoModelForMaskedLM, TrainingArguments, Trainer, TrainerCallback
    from peft import LoraConfig, get_peft_model
    from src.varmodel_MT_lora5_linear import CYPVarAM
    from src.utils.training_utils import set_seed

    set_seed(42)

    print('Loading data...')
    with open(args.data_file, 'rb') as f:
        df = pickle.load(f)
    df = df[df['variant'] == 'missense'].copy().reset_index(drop=True)
    print(f'  Total samples: {len(df)}')

    if args.full_data:
        train_df = df
        print(f'  Full data mode: Train={len(train_df)}')
    else:
        from sklearn.model_selection import train_test_split
        train_df, val_df = train_test_split(df, test_size=0.05, random_state=42)
        train_df = train_df.reset_index(drop=True)
        val_df = val_df.reset_index(drop=True)
        print(f'  Train: {len(train_df)}, Val: {len(val_df)}')

    LABEL_COLS = ['am_score', 'esm1v_score', 'foldx_score']
    for col in LABEL_COLS:
        train_df[col] = train_df[col].astype('float32')

    label_means = [float(train_df[c].mean()) for c in LABEL_COLS]
    label_stds  = [float(train_df[c].std())  for c in LABEL_COLS]

    thresholds = [
        [0.340,  0.564 ],   # am_score
        [0.000,  4.000 ],   # esm1v_score
        [0.000,  1.500 ],   # foldx_score
    ]

    print('Label stats & class balance (train):')
    for i, c in enumerate(LABEL_COLS):
        lo, hi = thresholds[i]
        v = train_df[c].values
        c0=(v<lo).sum(); c1=((v>=lo)&(v<=hi)).sum(); c2=(v>hi).sum(); n=len(v)
        print(f'  {c:<20}: [{lo:.3f},{hi:.3f}]  {c0/n:.1%}/{c1/n:.1%}/{c2/n:.1%}')

    print(f'Config: temp={args.temperature} bs={args.batch_size} lora_lr={args.lora_lr} other_lr={args.other_lr} v2l_w={args.cwcl_v2l_weight} lcls={args.lambda_cls} lcwcl={args.lambda_cwcl} epochs={args.epochs} full_data={args.full_data} regression={args.regression} film={not args.no_film} no_proj={args.no_proj}')

    esm_model = AutoModelForMaskedLM.from_pretrained(
        '/home/jovyan/hyunho/.cache/huggingface/hub/models--Synthyra--ESMplusplus_small/snapshots/main',
        trust_remote_code=True
    )
    tokenizer = esm_model.tokenizer
    intermed_list = [
        f'{i}.{m}' for i in range(30) if i > args.lora_min_layer
        for m in ['attn.layernorm_qkv.1', 'attn.out_proj', 'ffn.1', 'ffn.3']
    ]
    lora_esm = get_peft_model(esm_model,
        LoraConfig(r=args.lora_r, lora_alpha=args.lora_r, bias='none', target_modules=intermed_list))
    model = CYPVarAM(
        esm_model=lora_esm, dropout=0.1, input_size=960, hidden_size=300,
        num_tasks=3, temperature=args.temperature,
        cwcl_v2l_weight=args.cwcl_v2l_weight,
        lambda_cls=args.lambda_cls, lambda_cwcl=args.lambda_cwcl,
        label_means=label_means, label_stds=label_stds, thresholds=thresholds,
        use_regression=args.regression,
        use_film=not args.no_film,
        cwcl_use_diff=args.cwcl_use_diff,
        cwcl_raw_label_sim=args.cwcl_raw_label_sim,
        plain_contrastive=args.plain_contrastive,
        no_proj=args.no_proj,
    )
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'Trainable params: {trainable:,}')

    print('Tokenizing...')
    enc1 = tokenizer(list(train_df['wt_seq'].values), padding=True)
    enc2 = tokenizer(list(train_df['Sequence'].values), padding=True)

    from src.utils.esmfinetune_3labels import (
        MultiTaskVarDataset, TripletFromPairsDataset, MultiTaskTripletCollator,
    )
    train_dataset = TripletFromPairsDataset(
        MultiTaskVarDataset(enc1, enc2,
            train_df[['am_score']].values,
            train_df[['esm1v_score']].values,
            train_df[['foldx_score']].values,
        ),
        train_df['wt_seq'].tolist()
    )

    class EMAParamCallback(TrainerCallback):
        def __init__(self, decay=0.999):
            self.decay = decay; self._ema = {}
        def _trainable(self, m):
            return [(n,p) for n,p in m.named_parameters() if p.requires_grad]
        @torch.no_grad()
        def on_train_begin(self, args, state, control, model=None, **kw):
            if model: self._ema = {n: p.detach().cpu().clone() for n,p in self._trainable(model)}
        @torch.no_grad()
        def on_step_end(self, args, state, control, model=None, **kw):
            if not model: return
            for n,p in self._trainable(model):
                if n in self._ema: self._ema[n].mul_(self.decay).add_(p.detach().cpu(), alpha=1-self.decay)
        @torch.no_grad()
        def on_save(self, args, state, control, model=None, **kw):
            if not model: return
            torch.save({'ema': self._ema},
                os.path.join(args.output_dir, f'checkpoint-{state.global_step}', 'ema.pt'))

    optimizer = torch.optim.AdamW([
        {'params': [p for n,p in model.named_parameters() if p.requires_grad and 'lora_' in n],     'lr': args.lora_lr},
        {'params': [p for n,p in model.named_parameters() if p.requires_grad and 'lora_' not in n], 'lr': args.other_lr},
    ], weight_decay=1e-4)

    Trainer(
        model=model,
        args=TrainingArguments(
            output_dir=args.output_dir,
            per_device_train_batch_size=args.batch_size,
            per_device_eval_batch_size=args.batch_size,
            gradient_accumulation_steps=1,
            num_train_epochs=args.epochs,
            eval_strategy='no', save_strategy='epoch',
            seed=42, data_seed=42, label_names=['labels'],
            dataloader_drop_last=True, lr_scheduler_type='cosine',
            warmup_ratio=0.05, max_grad_norm=5, bf16=True, dataloader_num_workers=0,
        ),
        train_dataset=train_dataset, tokenizer=tokenizer,
        data_collator=MultiTaskTripletCollator(),
        optimizers=(optimizer, None), callbacks=[EMAParamCallback(0.999)],
    ).train()
    print(f'Done -> {args.output_dir}')
