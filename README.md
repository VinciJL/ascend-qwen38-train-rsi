# Qwen3.8-27B Ascend 950PR LoRA training benchmark data

Data and fixed evaluator for the PenguinHarness Benchmark package
[`ascend-qwen38-train-rsi`](https://github.com/Prism-Shadow/penguin-harness-benchmark/tree/main/packages/ascend-qwen38-train-rsi).

## Task

Make the fixed Qwen3.8-27B LoRA training step on one node with two Ascend 950PR
NPUs run faster without changing what it computes. The model, LoRA target
modules, loss, optimizer and schedule, dtype policy, data stream, seed and batch
shapes are fixed; framework, operator, communication and FSDP configuration
changes that preserve the training contract are allowed.

## Files

| File | Role |
| --- | --- |
| `evaluator/train_eval.sh` | Fixed evaluator entry point. Installs to `/opt/ascend-train-rsi/train_eval.sh`. |
| `evaluator/train_step.py` | Fixed training harness. Installs to `/opt/ascend-train-rsi/train_step.py`. Must not be edited. |
| `evaluator/AGENTS.md` | Search contract for the RSI agent. Installs to `/opt/ascend-train-rsi/AGENTS.md`. |
| `evaluator/reference_baseline.json` | Reference baseline run (machine-readable) and fixed constants. |

The fixed files are pinned by the sha256 values in `evaluator/reference_baseline.json`. Do not edit them.

## Environment

- One node, **2 × Ascend 950PR** (128 GB HBM each), `ASCEND_RT_VISIBLE_DEVICES=0,1`, HCCL, one process per device.
- Python 3.11, CANN 9.2.1, torch 2.10.0+cpu, torch_npu 2.10.0.post7, transformers 5.23.0.
- Qwen3.8-27B bf16 weights at `/opt/models/Qwen3.8-27B-bf16` (from ModelScope `Qwen/Qwen3.8-27B`). The weights are never modified on disk.
- Training uses the text path; the vision tower stays frozen.

## Run

```bash
export RUN_ROOT=/opt/ascend-train-rsi
mkdir -p "$RUN_ROOT"
install -m 0755 evaluator/train_eval.sh "$RUN_ROOT/"
install -m 0644 evaluator/train_step.py "$RUN_ROOT/"
install -m 0644 evaluator/AGENTS.md "$RUN_ROOT/"
bash "$RUN_ROOT/train_eval.sh" <tag>
```

`train_eval.sh` runs `torchrun --nproc_per_node=2` on `train_step.py` with the
fixed arguments (`--steps 8 --warmup 2 --seq-len 1024 --micro-batch 1
--grad-accum 1 --lora-r 16 --lora-alpha 32`) and prints the last JSON line from
the log:

```json
{"status":"ok","step_time_ms":13896.083,"tokens_per_s":147.4,"mfu":0.0243,"peak_hbm_gb":76.32,"comm_stall_pct":null,"loss_first":12.947208,"loss_last":12.655046,"lora_modules":256,"params_b":13.488}
```

A run that exits non-zero or produces no JSON is reported as `status: crash`.
The evaluator's own safety timeout is 1200 s. Run one evaluation at a time.

## Baseline and scoring

The delivered baseline (`baseline_full`) measured **13,896.083 ms/step**,
147.4 tokens/s, 76.32 GB peak HBM, `loss_first` 12.947208 and `loss_last`
12.655046. Scoring uses `s = 13896.083 / step_time_ms` after the training
contract gate passes; see the benchmark package's
`CASE-001-qwen38-ascend-train-lora/rubric/README.md` for the exact rubric.

This repository holds only the task data and fixed evaluator. Evaluation
results and the evolution record live in the evaluation experiment and its
linked archive.
