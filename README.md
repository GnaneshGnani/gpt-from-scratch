# GPT From Scratch

End-to-end GPT-style language model training stack on FineWeb-Edu.

## What Is Implemented

- FineWeb-Edu download and preprocessing in `data/`.
- Byte-level BPE tokenizer training from scratch.
- Packed binary token arrays for efficient pretraining.
- PyTorch GPT model, DDP training, checkpoints, metrics, plots, eval, and generation.
- Scratch causal attention implementation with explicit Q/K/V projections.
- Learned positional embeddings by default, with RoPE available as an ablation.
- Model-only checkpoint initialization for text fine-tuning.
- Baseline and ablation runs.
- Scale-aware sweep across tiny, small, and medium models on 8 A5000 GPUs.
- Full processed-data quality scan under `analysis/data_quality_report.py`.
- Active quality-filtered ablation preparation and gamma training watcher.

## Main Results

- Best baseline/ablation run: `no_dropout`, validation loss about `3.88`, perplexity about `48.3`.
- Scale sweep:
  - tiny: validation loss `5.2614`, perplexity `192.76`
  - small: validation loss `4.7072`, perplexity `110.74`
  - medium: validation loss `4.3553`, perplexity `77.89`

## Reports

- Ablations: `reports/gpt_ablation_report.md`
- Scale report: `reports/pretraining_scale/scale_report.md`
- Scale plots: `reports/pretraining_scale/loss_vs_params.png`, `reports/pretraining_scale/throughput_vs_params.png`
- Data quality report: `reports/data_quality/data_quality_report.md`
- Data quality summary: `reports/data_quality/data_quality_summary.json`
- Quality-filtered ablation target: `artifacts/ablations/quality_filtered_small`

## Run Environment

```bash
source /fs/nexus-scratch/gnanesh/script.sh
cd /fs/nexus-scratch/gnanesh/gpt
export PYTHONPATH=/fs/nexus-scratch/gnanesh/gpt:/fs/nexus-scratch/gnanesh/gpt/src
```

## Key Runners

```bash
bash /fs/nexus-scratch/gnanesh/run_logs/gpt_scale/start_gpt_scale_gamma_a5000.sh
python3 -u analysis/data_quality_report.py
bash /fs/nexus-scratch/gnanesh/run_logs/gpt_quality_ablation/prepare_quality_filtered_tokens.sh
bash /fs/nexus-scratch/gnanesh/run_logs/gpt_quality_ablation/watch_and_train_quality_filtered_gamma.sh
```

For the complete command history, see `ABLATION_COMMANDS.md` and `/fs/nexus-scratch/gnanesh/run_logs/gpt*`.
