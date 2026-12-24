"""Paired GRPO-vs-SFT test, conditions 1-3 of docs/PREREG_grpo_v2.md section 5.
Guardrails (section 7) are read from the eval and audit reports, not here.

    python -m longctx.compare --control sft.trajectories.jsonl \
        --treatment seed0.trajectories.jsonl seed1... seed2...
"""

from __future__ import annotations

import argparse
import json

import numpy as np

from .common import resolve_path
from .schema import read_jsonl

MIN_EFFECT = 0.05
ALPHA = 0.05
N_SEEDS = 3


def correctness(trajs: list[dict]) -> dict[str, float]:
    out: dict[str, float] = {}
    for t in trajs:
        if t["instance_id"] in out:
            raise ValueError(f"duplicate instance {t['instance_id']}")
        out[t["instance_id"]] = float(t["correct"])
    return out


def compare(control: list[dict], treatments: list[list[dict]], *, resamples: int = 100_000,
            seed: int = 0) -> dict:
    base = correctness(control)
    runs = [correctness(t) for t in treatments]
    if any(r.keys() != base.keys() for r in runs):
        raise ValueError("every file must cover exactly the same instances")
    ids = sorted(base)
    c = np.array([base[i] for i in ids])
    t = np.array([[r[i] for i in ids] for r in runs])
    per_seed = (t - c).mean(axis=1)
    d = t.mean(axis=0) - c
    observed = d.mean()

    rng = np.random.default_rng(seed)
    n, extreme, boot = len(d), 0, []
    for start in range(0, resamples, 2000):
        k = min(2000, resamples - start)
        signs = rng.integers(0, 2, size=(k, n)) * 2 - 1
        extreme += int((np.abs(signs @ d / n) >= abs(observed) - 1e-12).sum())
        boot.append(d[rng.integers(0, n, size=(k, n))].mean(axis=1))
    p = (extreme + 1) / (resamples + 1)
    lo, hi = np.percentile(np.concatenate(boot), [2.5, 97.5])

    return {
        "n": n, "seeds": len(runs),
        "control_accuracy": float(c.mean()), "treatment_accuracy": float(t.mean()),
        "difference": float(observed), "ci95": [float(lo), float(hi)], "p_value": float(p),
        "per_seed_difference": [float(x) for x in per_seed],
        "discordant_rate": float(np.mean(t != c)),
        # tolerance so a difference of exactly +0.05 is not lost to float rounding
        "conditions_1_to_3_met": bool(len(runs) == N_SEEDS and observed >= MIN_EFFECT - 1e-12
                                      and p < ALPHA and (per_seed > 0).all()),
    }


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--control", required=True)
    ap.add_argument("--treatment", nargs="+", required=True, help="one trajectories file per seed")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    load = lambda p: list(read_jsonl(resolve_path(p)))
    rep = compare(load(args.control), [load(p) for p in args.treatment])
    print(json.dumps(rep, indent=1))
    if args.out:
        out = resolve_path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(rep, indent=1) + "\n")


if __name__ == "__main__":
    main()
