# Pre-registration: GRPO v2

**Status: in force from the commit that carries this line (2026-12-31), made by Manas before any
GRPO job.** From then on this file changes only by dated entries under "Amendments".

## 1. History this run follows

| run | setting | outcome |
|---|---|---|
| v1a | LoRA lr 1e-5, 65 steps | no measurable change from SFT on held-out data |
| v1b | LoRA lr 3e-5 | diverged: KL 0.15 -> 0.51 -> 3.50 over 20 steps, invalid actions 5% -> 36%, COMPRESS use 0.95 -> 0.37 (commit `fa5e0be`) |

Changes since both: advantages are `R - group mean` (no division by the group std), the loss
is divided by the constant `B x G`, and dropout is off. None of these has been run on a model.

**The v1 outputs, checkpoints included, were lost in a cluster storage failure.** Their numbers
above and in section 7 are from the README and notes and cannot be checked. Everything is re-run.

## 1a. Rebuilding the starting point (before GRPO)

Each stage must pass before the next job is submitted.

| stage | pass condition |
|---|---|
| LLM baselines, answer-only and reasoning, on `id_test` + `ood_test` | no-read near chance (0.017), single-chunk far below full document, full document (reasoning) >= 0.70 |
| base model in the environment | reported; no threshold |
| SFT on **derivation-showing** teacher rows (`34fa0ba`, never trained before) | `dev` accuracy above the single-chunk baseline (0.182) |

This SFT policy is not the v1 policy: its teacher shows the alphabetical comparison that picks a
chunk. Its numbers do not replace the v1 table like for like.

**Comparison, fixed now:** also train SFT on the old assertion-style rows (the Mac's 19 Sep file,
kept as `sft_old_teacher.jsonl`), same settings and seed. Measure: off-target read rate from `diagnose` on `id_test`,
greedy. Derivation "helps" if it is at least 0.10 lower. GRPO starts from the derivation policy
unless its `dev` accuracy is more than 0.05 below the old-teacher policy's.

**Hardware and account (set 2026-12-24, before any v2 result).** All model runs use VT ARC Owl B200
(`b200_normal_q`, `owl_b200_normal_short`), account `tml_2026`, and the `lcn` env (torch 2.13.0
cu130, vLLM 0.29.0, transformers 5.17.0). Policies that are compared use the same GPU type and the
same inference backend: vLLM if the check job passes, otherwise `--backend hf` for all of them.

**Gate order:** the full SFT runs are submitted only after the baseline results have been read and
pass, even though this costs a second queue wait. A 10-step SFT setup test is allowed before that.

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

| metric | lost v1 SFT, sampled, for reference | GRPO must be |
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
- **120 steps each**, one 23 h job. The count was sized from A100 timing: it is confirmed or
  changed by amendment after the B200 smoke run and before the sweep.
- No seed is dropped or rerun for a bad result. A job killed by the cluster resumes from its
  last snapshot and the resume is noted (optimizer state is not saved).

## 10. Budget and stop-loss

Not yet measured on B200. The v1 notes give about 10 min/step on 4 A100, which would be about 80
GPU-hours for the sweep and 240 for three seeds; treat that as a likely overestimate and replace it
with the smoke-run timing.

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
- [ ] `quota` and the filesystem of the checkout and `HF_HOME`: there is room, and it is not the
      storage that failed.
- [ ] The B200 check job passes on the `lcn` env (vLLM inference, 8 instances) and the model weights
      are cached.
- [ ] The 10-step SFT test logs no `WARNING dropped` setting and its loss falls.
      (2026-12-27: loss fell 2.245 to 2.012, but `warmup_ratio` was dropped by transformers 5.x.
      Fixed in `common.supported_config_kwargs`; the full SFT log must show it remapped to
      `warmup_steps`.)
- [ ] `git status` is clean, then pull; record the commit hash.
- [ ] `sacctmgr -n show assoc user=$USER account=tml_2026 format=account,qos%200` lists
      `owl_b200_normal_short`. Submit from an Owl login node.
- [ ] `pytest` passes, **including `test_disable_dropout`** (skipped on the Mac).
- [ ] `sha256sum data/v1/*.jsonl` matches the table below. These files are not in git.
- [ ] After section 1a: the new SFT adapter is copied off the cluster.
- [ ] `HF_HOME` and `WANDB_DIR` are under `/home/$USER` (the `/projects` defaults in
      `arc_env.sh` may not be writable).
- [ ] Do **not** use `scripts/train_all.sh`: it chains GRPO onto SFT with no gate in between.
- [ ] Always set `OUT`, one directory per run, so no run overwrites another.

Before trusting a job:
- [ ] 5-step smoke run: step 0 KL near 0, no invalid-action spike, minutes per step recorded,
      adapter saved, and it loads in a greedy eval.
- [ ] Greedy SFT control evaluated on `dev`, `confirm`, `id_test`, `ood_test`.

| file | sha256 (first 16) |
|---|---|
| `train.jsonl` | `dfe5a3609b9b4c31` |
| `id_test.jsonl` | `ffe5c5f9aa564ca9` |
| `ood_test.jsonl` | `e80bc7340bd34b93` |
| `sft.jsonl` (new teacher) | `2aa9d1455db8daeb` |
| `dev.jsonl` | `83de9441a3cd73d4` |
| `confirm.jsonl` | `c204976f6bd1cfa1` |

**After every stage, copy the outputs off ARC** (run on the Mac), then commit `results/`:

```bash
rsync -av <arc-login>:<checkout>/results/ results/
rsync -av --exclude 'sft-merged-*' <arc-login>:<checkout>/checkpoints/ checkpoints/
```

Rebuild order (Owl login node, from the repo root):

```bash
export HF_HOME=/home/$USER/hf_cache WANDB_DIR=/home/$USER/wandb CONDA_ENV=/home/$USER/miniconda3/envs/lcn
SB="--account=tml_2026 --partition=b200_normal_q --qos=owl_b200_normal_short --mail-user=$USER@vt.edu"
longctx generate --out data/v1
longctx teacher --instances data/v1/train.jsonl --out data/v1/sft.jsonl

JOB=baselines                 sbatch $SB --gres=gpu:1 scripts/arc_infer.slurm
JOB=baselines REASONING=1     sbatch $SB --gres=gpu:1 scripts/arc_infer.slurm
JOB=eval                      sbatch $SB --gres=gpu:1 scripts/arc_infer.slurm
# only after the baselines pass:
sbatch $SB --gres=gpu:4 scripts/arc_sft.slurm
# SFT gate (dev) and reference numbers (id_test, ood_test)
JOB=eval GREEDY=1 TAG=sft ADAPTER=checkpoints/v1/sft-qwen2.5-7b-instruct \
INSTANCES="data/v1/dev.jsonl" sbatch $SB --gres=gpu:1 scripts/arc_infer.slurm
JOB=eval GREEDY=1 TAG=sft_heldout ADAPTER=checkpoints/v1/sft-qwen2.5-7b-instruct \
sbatch $SB --gres=gpu:1 scripts/arc_infer.slurm
```

Old-teacher comparison. The current code cannot regenerate the old rows, so copy them from the Mac:

```bash
# on the Mac, from the repo root
rsync -av data/v1/sft_old_teacher.jsonl <arc-login>:<checkout>/data/v1/

# on Owl, same exports and SB as above; flags after the script name override the launcher's paths
sha256sum data/v1/sft_old_teacher.jsonl          # starts 9cabc367dc57f18b
sbatch $SB --gres=gpu:4 scripts/arc_sft.slurm \
  --sft-data data/v1/sft_old_teacher.jsonl --out checkpoints/v1/sft-old-teacher

# once it finishes
JOB=eval GREEDY=1 TAG=sft_old ADAPTER=checkpoints/v1/sft-old-teacher \
INSTANCES="data/v1/dev.jsonl" sbatch $SB --gres=gpu:1 scripts/arc_infer.slurm
JOB=eval GREEDY=1 TAG=sft_old_heldout ADAPTER=checkpoints/v1/sft-old-teacher \
sbatch $SB --gres=gpu:1 scripts/arc_infer.slurm

# after both teachers' evals: compare `read off target`, id column (CPU, login node)
for t in sft_heldout sft_old_heldout; do
  longctx diagnose --instances data/v1/id_test.jsonl \
    --trajectories results/v1/eval_$t.trajectories.jsonl --out results/v1/diagnose_$t.json
done
```

Smoke run (from the repo root on ARC):

```bash
HF_HOME=/home/$USER/hf_cache WANDB_DIR=/home/$USER/wandb \
CONDA_ENV=/home/$USER/miniconda3/envs/lcn \
OUT=checkpoints/v1/grpo-v2-smoke LR=1e-5 SAVE_EVERY=5 \
sbatch --account=tml_2026 --partition=b200_normal_q --qos=owl_b200_normal_short \
  --gres=gpu:4 --time=02:00:00 --mail-user=$USER@vt.edu \
  scripts/arc_grpo.slurm --max-steps 5 --seed 0
```

Evaluation and test (same `SB`, 1 GPU):

```bash
# greedy SFT control: merged model, no adapter
JOB=eval GREEDY=1 TAG=v2_sft INSTANCES="data/v1/confirm.jsonl" \
MODEL=checkpoints/v1/sft-merged-qwen2.5-7b-instruct sbatch $SB --gres=gpu:1 scripts/arc_infer.slurm
# one per seed: add ADAPTER=checkpoints/v1/grpo-v2-seed0 TAG=v2_seed0

python -m longctx.compare --control results/v1/eval_v2_sft.trajectories.jsonl \
  --treatment results/v1/eval_v2_seed{0,1,2}.trajectories.jsonl --out results/v1/compare_v2.json
```

The script checks conditions 1-3 of section 5. Condition 4 (guardrails) is read from the
`eval_*.json` and `audit_*.json` reports.

## Amendments

Both entries below were made on 2026-12-31, before any GRPO job.

1. **The 5-step smoke run (section 11) is dropped.** The first sweep job (lr 1e-5) takes its place:
   the other two rates start only if it finishes cleanly. Its step-0 KL, invalid actions, minutes
   per step and saved adapter are checked there, and the 120-step count in section 9 is confirmed or
   amended from its timing before any headline run.
2. **The old-teacher comparison (section 1a) is invalid.** The old rows carry the earlier system
   prompt and map header, but the policy was evaluated with the current ones. Observed on `dev`:
   derivation 0.737, old 0.167; no claim about the teacher is made from this. GRPO starts from the
   derivation policy.
