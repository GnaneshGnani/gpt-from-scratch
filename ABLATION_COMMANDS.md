# GPT Ablation Command List

Run from `/fs/nexus-scratch/gnanesh/gpt` unless a command says otherwise.

## 1. Environment

```bash
cd /fs/nexus-scratch/gnanesh/gpt
source /fs/nexus-scratch/gnanesh/script.sh
export PYTHONPATH=/fs/nexus-scratch/gnanesh/gpt:/fs/nexus-scratch/gnanesh/gpt/src
export HF_HOME=/fs/nexus-scratch/gnanesh/.cache/huggingface
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4
```

## 2. Data Pipeline

Download the FineWeb-Edu sample used for this project:

```bash
python3 -u data/download_data.py \
  --dataset HuggingFaceFW/fineweb-edu \
  --config sample-10BT \
  --split train \
  --max-docs 2000000 \
  --docs-per-shard 100000 \
  --output-dir data/fineweb_edu_sample_10bt \
  --manifest-path artifacts/data_download_manifest.json
```

Preprocess, filter, deduplicate, and split:

```bash
python3 -u data/preprocess.py \
  --raw-dir data/fineweb_edu_sample_10bt \
  --processed-dir data/processed/fineweb_edu \
  --min-chars 200 \
  --val-percent 1 \
  --report-path artifacts/preprocess_report.json
```

Train the current 16k byte-level BPE tokenizer:

```bash
python3 -u src/tokenizer/bpe_trainer.py \
  --input-path data/processed/fineweb_edu/train.jsonl.gz \
  --output-path artifacts/tokenizers/fineweb_edu_bpe_16k/tokenizer.json \
  --vocab-size 16000 \
  --min-frequency 5 \
  --max-docs 100000 \
  --resume \
  --checkpoint-interval-docs 5000 \
  --checkpoint-interval-merges 25 \
  --report-path artifacts/tokenizer_report_16k_100k.json
```

Tokenize and pack train/validation memmaps:

```bash
python3 -u src/tokenize_data.py \
  --tokenizer-path artifacts/tokenizers/fineweb_edu_bpe_16k/tokenizer.json \
  --train-input data/processed/fineweb_edu/train.jsonl.gz \
  --val-input data/processed/fineweb_edu/validation.jsonl.gz \
  --train-output data/tokens/fineweb_edu_bpe16k_train.bin \
  --val-output data/tokens/fineweb_edu_bpe16k_val.bin \
  --max-train-tokens 200000000 \
  --max-val-tokens 10000000 \
  --report-path artifacts/tokenization_report_bpe16k.json
```

## 3. Current Batch Runs

These are the ablation launchers used for the completed runs. They avoid
`torchrun` because the batch environment did not expose that binary consistently; use
`python3 -m torch.distributed.run` instead.

Gamma, 8 A5000s, account `gamma`:

```bash
sbatch /fs/nexus-scratch/gnanesh/run_logs/gpt_systems_ablation/gamma_a5000_ablation.sbatch
```

Runs RoPE/no-dropout pretraining, text SFT fine-tuning from the pretrained
checkpoint, small tensor-parallel training, summaries, and comparison.

Focused retry for only the small tensor-parallel item:

```bash
sbatch /fs/nexus-scratch/gnanesh/run_logs/gpt_systems_ablation/gamma_a5000_tp_retry.sbatch
```

Clean architecture controls:

```bash
sbatch /fs/nexus-scratch/gnanesh/run_logs/gpt_systems_ablation/gamma_a5000_arch_controls.sbatch
sbatch /fs/nexus-scratch/gnanesh/run_logs/gpt_systems_ablation/gamma_a5000_missing_arch_controls.sbatch
```

These run learned+SDPA, RoPE+SDPA, and learned+SDPA+no-dropout controls. The
second script is the storage-failure retry that resumes only missing controls.

Tron, 4 A6000s, account `nexus`:

```bash
sbatch /fs/nexus-scratch/gnanesh/run_logs/gpt_systems_ablation/tron_a6000_systems.sbatch
```

Runs FSDP, 300M DDP, medium tensor parallelism, pipeline partitioning,
summaries, and comparison.

Matched 400-step DDP/FSDP/pipeline controls:

```bash
sbatch /fs/nexus-scratch/gnanesh/run_logs/gpt_systems_ablation/tron_a6000_matched_systems.sbatch
```

Scavenger, 4 L40S, account `scavenger`:

```bash
sbatch /fs/nexus-scratch/gnanesh/run_logs/gpt_systems_ablation/scavenger_attention_ablation.sbatch
```

Runs manual scratch attention, SDPA attention, and forced FlashAttention on the
same small model/token budget.

Monitor:

```bash
squeue -u $USER -o "%.18i %.9P %.24j %.8u %.2t %.10M %.10l %.6D %R"
tail -80 /fs/nexus-scratch/gnanesh/run_logs/gpt_systems_ablation/gamma_a5000_<jobid>.out
tail -80 /fs/nexus-scratch/gnanesh/run_logs/gpt_systems_ablation/tron_a6000_<jobid>.out
tail -80 /fs/nexus-scratch/gnanesh/run_logs/gpt_systems_ablation/scavenger_attention_<jobid>.out
```

## 4. Individual Pretraining Ablations

Baseline:

```bash
python3 -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=4 \
  src/train.py \
  --config configs/baseline_bpe.yaml
```

Small model:

```bash
python3 -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=4 \
  src/train.py \
  --config configs/ablation_small.yaml
```

Short context:

```bash
python3 -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=4 \
  src/train.py \
  --config configs/ablation_short_context.yaml
```

No dropout:

```bash
python3 -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=4 \
  src/train.py \
  --config configs/ablation_no_dropout.yaml
```

RoPE:

```bash
python3 -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=8 \
  src/train.py \
  --config configs/ablation_rope.yaml
```

Learned absolute embeddings with SDPA:

```bash
python3 -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=8 \
  src/train.py \
  --config configs/ablation_sdpa.yaml
```

Learned absolute embeddings with SDPA and no dropout:

```bash
python3 -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=8 \
  src/train.py \
  --config configs/ablation_sdpa_no_dropout.yaml
```

RoPE with no dropout:

```bash
python3 -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=8 \
  src/train.py \
  --config configs/ablation_rope_no_dropout.yaml
```

Fixed-token scale sweep:

```bash
python3 -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=8 src/train.py --config configs/scale_tiny_100m_8xa5000.yaml
python3 -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=8 src/train.py --config configs/scale_small_100m_8xa5000.yaml
python3 -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=8 src/train.py --config configs/scale_medium_100m_8xa5000.yaml
```

Attention backend comparison:

```bash
python3 -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=4 src/train.py --config configs/ablation_attention_manual_small.yaml
python3 -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=4 src/train.py --config configs/ablation_attention_sdpa_small.yaml
python3 -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=4 src/train.py --config configs/ablation_attention_flash_small.yaml
```

## 5. Systems Ablations

FSDP:

```bash
python3 -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=4 \
  src/train_fsdp.py \
  --config configs/system_fsdp_a6000_medium.yaml
```

DDP 300M:

```bash
python3 -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=4 \
  src/train.py \
  --config configs/system_ddp_300m_a6000.yaml
```

Tensor parallel, medium. This entrypoint shards feed-forward layers with
PyTorch TP and keeps attention replicated until local-head-aware attention TP is
implemented:

```bash
python3 -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=4 \
  src/train_tp.py \
  --config configs/system_tp_a6000_medium.yaml
```

Tensor parallel, small:

```bash
python3 -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=8 \
  src/train_tp.py \
  --config configs/system_tp_a5000_small.yaml
```

Pipeline partitioning:

```bash
python3 -u src/train_pp.py \
  --config configs/system_pp_a6000_medium.yaml \
  --num-stages 4
```

Matched 400-step systems controls:

```bash
python3 -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=4 src/train.py --config configs/system_ddp_a6000_medium_400.yaml
python3 -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=4 src/train_fsdp.py --config configs/system_fsdp_a6000_medium_400.yaml
python3 -u src/train_pp.py --config configs/system_pp_a6000_medium_400.yaml --num-stages 4
```

Large-model systems launchers:

```bash
sbatch /fs/nexus-scratch/gnanesh/run_logs/gpt_large_model/gamma_a5000_05b_block_ablation.sbatch
sbatch /fs/nexus-scratch/gnanesh/run_logs/gpt_large_model/scavenger_l40s_05b_tp_pp.sbatch
sbatch /fs/nexus-scratch/gnanesh/run_logs/gpt_large_model/scavenger_a6000_1b_smoke.sbatch
sbatch /fs/nexus-scratch/gnanesh/run_logs/gpt_large_model/tron_a6000_05b_long.sbatch
```

Individual large-model commands:

```bash
python3 -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=8 \
  src/train_fsdp.py \
  --config configs/system_fsdp_05b_a5000_block1024.yaml

python3 -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=8 \
  src/train_fsdp.py \
  --config configs/system_fsdp_05b_a5000_block2048.yaml

python3 -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=8 \
  src/train_fsdp.py \
  --config configs/system_fsdp_1b_scavenger_smoke.yaml

python3 -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=4 \
  src/train_tp.py \
  --config configs/system_tp_05b_a6000_200.yaml

python3 -u src/train_pp.py \
  --config configs/system_pp_05b_a6000_200.yaml \
  --num-stages 4

python3 -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=4 \
  src/train_fsdp.py \
  --config configs/system_fsdp_05b_a6000_long.yaml
```

The large pipeline run is a sequential layer partition. It uses an untied output
head because the token embedding is on the first stage and the final head is on
the last stage.

## 6. Text Fine-Tuning

Download Dolly and format it as instruction text:

```bash
python3 -u data/download_finetune_data.py \
  --dataset databricks/databricks-dolly-15k \
  --output-path data/finetune/dolly_15k.jsonl
```

Prepare train/validation JSONL.GZ:

```bash
python3 -u data/prepare_finetune.py \
  --input-path data/finetune/dolly_15k.jsonl \
  --output-dir data/finetune/dolly \
  --val-percent 5
```

Tokenize fine-tuning data:

```bash
python3 -u src/tokenize_data.py \
  --tokenizer-path artifacts/tokenizers/fineweb_edu_bpe_16k/tokenizer.json \
  --train-input data/finetune/dolly/train.jsonl.gz \
  --val-input data/finetune/dolly/validation.jsonl.gz \
  --train-output data/tokens/finetune_train.bin \
  --val-output data/tokens/finetune_val.bin \
  --max-train-tokens 200000000 \
  --max-val-tokens 10000000 \
  --report-path artifacts/finetune_tokenization_report.json
```

Fine-tune from pretrained weights with a fresh optimizer:

```bash
python3 -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=8 \
  src/train.py \
  --config configs/finetune_text.yaml \
  --init-from artifacts/ablations/no_dropout/checkpoints/best.pt \
  --no-auto-resume
```

Resume the fine-tuning run:

```bash
python3 -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=8 \
  src/train.py \
  --config configs/finetune_text.yaml
```

## 7. Evaluation, Generation, Reports

Evaluate any checkpoint:

```bash
python3 -u src/evaluate.py \
  --checkpoint artifacts/runs/baseline_bpe/checkpoints/best.pt \
  --num-batches 200 \
  --output artifacts/runs/baseline_bpe/eval/best_eval.json
```

Generate text:

```bash
python3 -u src/generate.py \
  --checkpoint artifacts/runs/baseline_bpe/checkpoints/best.pt \
  --tokenizer artifacts/tokenizers/fineweb_edu_bpe_16k/tokenizer.json \
  --prompt "The future of artificial intelligence is" \
  --max-new-tokens 128 \
  --temperature 0.8 \
  --top-k 50 \
  --output-dir artifacts/runs/baseline_bpe/generations
```

Summarize and compare:

```bash
python3 -u analysis/summarize_run.py --run-dir artifacts/runs/baseline_bpe
python3 -u analysis/summarize_run.py --run-dir artifacts/ablations/no_dropout
python3 -u analysis/summarize_run.py --run-dir artifacts/ablations/sdpa
python3 -u analysis/summarize_run.py --run-dir artifacts/ablations/sdpa_no_dropout
python3 -u analysis/summarize_run.py --run-dir artifacts/ablations/rope
python3 -u analysis/summarize_run.py --run-dir artifacts/ablations/rope_no_dropout
python3 -u analysis/summarize_run.py --run-dir artifacts/finetunes/text_sft
python3 -u analysis/summarize_run.py --run-dir artifacts/systems/fsdp_a6000_medium
python3 -u analysis/summarize_run.py --run-dir artifacts/systems/ddp_300m_a6000
python3 -u analysis/summarize_run.py --run-dir artifacts/systems/ddp_a6000_medium_400
python3 -u analysis/summarize_run.py --run-dir artifacts/systems/fsdp_a6000_medium_400
python3 -u analysis/summarize_run.py --run-dir artifacts/systems/tp_a5000_small
python3 -u analysis/summarize_run.py --run-dir artifacts/systems/tp_a6000_medium
python3 -u analysis/summarize_run.py --run-dir artifacts/systems/pp_a6000_medium
python3 -u analysis/summarize_run.py --run-dir artifacts/systems/pp_a6000_medium_400
python3 -u analysis/summarize_run.py --run-dir artifacts/systems/fsdp_05b_a5000_block1024
python3 -u analysis/summarize_run.py --run-dir artifacts/systems/fsdp_05b_a5000_block2048
python3 -u analysis/summarize_run.py --run-dir artifacts/systems/tp_05b_l40s_200
python3 -u analysis/summarize_run.py --run-dir artifacts/systems/pp_05b_l40s_200
python3 -u analysis/summarize_run.py --run-dir artifacts/systems/fsdp_1b_scavenger_smoke
python3 -u analysis/compare_ablations.py
```

Main outputs:

```text
artifacts/ablation_report.json
reports/gpt_ablation_report.md
artifacts/<run>/config.json
artifacts/<run>/history.json
artifacts/<run>/metrics.jsonl
artifacts/<run>/throughput.json
artifacts/<run>/gpu_memory.json
artifacts/<run>/run_summary.json
artifacts/<run>/plots/
artifacts/<run>/checkpoints/
```
