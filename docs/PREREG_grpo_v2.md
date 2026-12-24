# Pre-registration: GRPO v2

**Status: DRAFT (2026-12-24). Not in force until Manas approves it and it is committed.**
Once any sweep job has been submitted, this file changes only by dated entries under
"Amendments".

## 1. History this run follows

| run | setting | outcome |
|---|---|---|
| v1a | LoRA lr 1e-5, 65 steps | no measurable change from SFT on held-out data |
| v1b | LoRA lr 3e-5 | diverged: KL 0.15 -> 0.51 -> 3.50 over 20 steps, invalid actions 5% -> 36%, COMPRESS use 0.95 -> 0.37 (commit `fa5e0be`) |

Changes since both: advantages are `R - group mean` (no division by the group std), the loss
is divided by the constant `B x G`, and dropout is off. None of these has been run on a model.

## 2. Question

Does GRPO on 2-3 hop instances improve on the SFT policy it starts from?

## 3. Policies compared

- **Control:** the merged SFT model, no adapter.
- **Treatment:** merged SFT + GRPO v2 adapter, taken at the **final pre-set step**. No picking
  the best snapshot.
- Both are evaluated with **greedy decoding** on the same instances with the same code commit.
  The sampled SFT numbers in the README are not the control.

## 4. Data

| split | n | hops | used for |
|---|---|---|---|
| `dev` (new, seed_base 500000) | 300 | 2, 3 | learning-rate selection only |
| `confirm` (new, seed_base 600000) | 1500 | 2, 3 | the primary test, run once |
| `ood_test` (existing) | 300 | 4, 5 | secondary |
| `id_test` (existing) | 300 | 2, 3 | comparison with the README tables; not tested |

`id_test` is not the primary set because v1 was already inspected on it.

## 5. Primary endpoint and decision rule

**Endpoint:** accuracy on `confirm`. Per instance: (mean correctness over the 3 seeds) minus
(SFT correctness).

**Test:** two-sided paired sign-flip permutation test on those differences, alpha 0.05, with a
bootstrap 95% interval over instances.

**GRPO counts as an improvement only if all of these hold:**
1. mean difference >= **+0.05**;
2. p < 0.05;
3. each of the 3 seeds has a positive difference;
4. every guardrail in section 7 passes.

Anything else is reported as "no improvement shown". A significant difference below +0.05 is
reported with its size and is not called an improvement.

Power: with n=1500 and an assumed 20% of instances differing between policies (a guess, to be
replaced by the measured rate in the report), the standard error is about 0.012, so +0.05 is
comfortably detectable. The interval covers instance sampling, not seed-to-seed variation.

## 6. Secondary (reported, never used to claim success)

OOD accuracy, accuracy by hops, steps over minimum, budget-exhausted rate, early wrong
answers, COMPRESS use, fact retention, the five audit probes, and `diagnose` (off-target
reads, re-reads).

## 7. Guardrails (greedy, per seed)

| metric | SFT, sampled, for reference | GRPO must be |
|---|---|---|
| ceiling violations, ID | 0.000 | <= 0.02 |
| ceiling violations, OOD | 0.017 | <= 0.05 |
| fact retention, ID | 0.982 | >= 0.95 |
| distractor share of wrong answers | 0.15 (ID and OOD pooled) | <= 0.25 |

If the greedy SFT control itself breaks one of these limits, amend before any GRPO evaluation.

## 8. Learning-rate sweep

- Rates 5e-6, 1e-5, 2e-5. 40 steps each, seed 0, `--kl-stop 0.5`.
- Disqualified: a KL stop, or a guardrail failure on `dev`.
- Selected: highest `dev` accuracy; a tie within 0.02 goes to the lower rate.
- If all three are disqualified, or all sit within 0.02 of SFT with KL below 0.02, stop and
  amend before spending more.

## 9. Headline runs

- Seeds **0, 1, 2** at the selected rate. `G=8`, `B=4` per GPU, 4 GPUs, `kl_beta=0.04`,
  `train_max_hops=3`, curriculum off.
- **120 steps each**, one 23 h job, if the smoke run shows about 10 min/step or better. The
  step count is fixed here, or by amendment after the smoke run and before the sweep.
- No seed is dropped or rerun for a bad result. A job killed by the cluster resumes from its
  last snapshot and the resume is noted (optimizer state is not saved).

## 10. Budget and stop-loss

At the measured v1 rate (about 10 min/step on 4 A100): sweep about 80 GPU-hours, three seeds
about 240 GPU-hours, evaluation a few more.

**Stop-loss: 2027-02-15.** If the rule in section 5 is not met by then, write it up as a
negative result. No further GRPO runs after a completed three-seed null.

## 11. Pre-flight (all boxes before the sweep)

Done on the Mac, 2026-12-24:
- [x] `dev` and `confirm` added to `configs/generator.yaml` and generated; confound audit passed
      (rejection rate 2.6% and 3.0%; `results/generation_report_v2_splits.json`).
- [x] Mechanical baselines on `dev` + `confirm`: no-read 0.000, single-chunk 0.182, full document
      1.000 (`results/baselines_mechanical_v2_splits.json`).
- [x] Paired test written and unit-tested (`src/longctx/compare.py`).

On the ARC login node:
- [ ] Copy existing `results/` and `checkpoints/v1/grpo-*` somewhere safe.
- [ ] `git status` is clean, then pull; record the commit hash.
- [ ] `sacctmgr -n show assoc user=$USER format=account,qos%80`: the account to submit under
      is still active (the docs name a spring 2026 class allocation).
- [ ] Generate the new splits (command below; the files are not in git). Back up
      `data/v1/generation_report.json` first: `--splits` rewrites it with only those splits.
- [ ] `pytest` passes, **including `test_disable_dropout`** (skipped on the Mac).
- [ ] `sha256sum data/v1/*.jsonl` matches the table below. These files are not in git.
- [ ] The SFT adapter exists, and `sft-merged-*/merged_from.json` points to it.
- [ ] `HF_HOME` and `WANDB_DIR` are under `/home/$USER` (the `/projects` defaults in
      `arc_env.sh` may not be writable).
- [ ] Do **not** use `scripts/train_all.sh`: it retrains SFT over the existing adapter.
- [ ] Always set `OUT`: the default path holds the v1 adapter.

Before trusting a job:
- [ ] 5-step smoke run: step 0 KL near 0, no invalid-action spike, minutes per step recorded,
      adapter saved, and it loads in a greedy eval.
- [ ] Greedy SFT control evaluated on `dev`, `confirm`, `id_test`, `ood_test`.

| file | sha256 (first 16) |
|---|---|
| `train.jsonl` | `96ba8c3c0036ad28` |
| `id_test.jsonl` | `78fee57a76e0b03e` |
| `ood_test.jsonl` | `94bb55bbb78d3a56` |
| `sft.jsonl` | `9cabc367dc57f18b` |
| `dev.jsonl` | `83de9441a3cd73d4` |
| `confirm.jsonl` | `c204976f6bd1cfa1` |

New splits (login node, inside the `lcn` env):

```bash
cp data/v1/generation_report.json /tmp/generation_report.$USER.json
longctx generate --out data/v1 --splits dev confirm
cp /tmp/generation_report.$USER.json data/v1/generation_report.json
```

Smoke run (from the repo root on ARC):

```bash
HF_HOME=/home/$USER/hf_cache WANDB_DIR=/home/$USER/wandb \
CONDA_ENV=/home/$USER/miniconda3/envs/lcn \
OUT=checkpoints/v1/grpo-v2-smoke LR=1e-5 SAVE_EVERY=5 \
sbatch --account=<checked above> --partition=a100_normal_q --qos=tc_a100_normal_short \
  --gres=gpu:a100:4 --time=02:00:00 --mail-user=$USER@vt.edu \
  scripts/arc_grpo.slurm --max-steps 5 --seed 0
```

Evaluation and test (same sbatch account, partition and QOS flags, 1 GPU):

```bash
# greedy SFT control: merged model, no adapter
JOB=eval GREEDY=1 TAG=v2_sft INSTANCES="data/v1/confirm.jsonl" \
MODEL=checkpoints/v1/sft-merged-qwen2.5-7b-instruct sbatch ... scripts/arc_infer.slurm
# one per seed: add ADAPTER=checkpoints/v1/grpo-v2-seed0 TAG=v2_seed0

python -m longctx.compare --control results/v1/eval_v2_sft.trajectories.jsonl \
  --treatment results/v1/eval_v2_seed{0,1,2}.trajectories.jsonl --out results/v1/compare_v2.json
```

The script checks conditions 1-3 of section 5. Condition 4 (guardrails) is read from the
`eval_*.json` and `audit_*.json` reports.

## Amendments

None.
