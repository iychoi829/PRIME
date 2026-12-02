"""Paired-bootstrap macro F1 for PRIME against other systems (MIMIC-IV).

Each system is an eval JSON written by scripts/eval_traj_softmerge.py (or any
file in the distrib_schema EvalRun format). The first --system is the anchor.
For each comparator, records both systems scored are resampled 1,000 times
with replacement (seed 42); both macro F1s are computed on every resample, so
the paired difference keeps within-record correlation.

Granularities: Code (three-character ICD-10 category, labels with support >= 5
among scorable records), ICD-10 chapter, CCSR body system, clinical group
(labels present in the ground truth). Predictions are the top 3 codes; ground
truth is the first 3 ICD-10 diagnoses after the cutoff.

--common restricts every system to the records that all listed systems scored
(the paper's tables use this intersection).

Example:
  python scripts/paper_pairwise_macro_f1.py \
      --system PRIME=work/results/prime.json \
      --system "Qwen + evolved prompts"=work/results/qwen_gepa.json \
      --system Qwen=work/results/qwen_base.json --common
"""
import argparse
import collections
import json
import sys
from pathlib import Path

import numpy as np

_LOCAL = str(Path(__file__).resolve().parent.parent)
if _LOCAL not in sys.path:
    sys.path.insert(0, _LOCAL)

from distrib_schema import load_eval_run

TOP_K = 3
N_BOOT = 1000
SEED = 42
MIN_SUPPORT = 5

# ---------- shared helpers ----------

def _g(e, f): return getattr(e, f, None)


def code3(e):
    c = (_g(e, "event_code") or "").upper()
    return c[:3] if c else ""


def fld(e, f):
    return (_g(e, f) or "").strip()


def macro_f1_from_mats(pm, gm):
    tp = (pm & gm).sum(0).astype(float)
    fp = (pm & ~gm).sum(0).astype(float)
    fn = (~pm & gm).sum(0).astype(float)
    denom = 2 * tp + fp + fn
    f1 = np.where(denom > 0, 2 * tp / denom, 0.0)
    return float(f1.mean()) if f1.size else 0.0


# ---------- MIMIC dataset ----------



def mimic_extract_pred_sets(pat):
    preds = pat.predicted[:TOP_K]
    gts = [e for e in pat.ground_truth[:TOP_K]
           if _g(e, "event_type") == "diagnosis" and _g(e, "icd_version") == "10"]
    return {
        "code":    ({code3(e) for e in preds if code3(e)},
                    {code3(e) for e in gts if code3(e)}),
        "chapter": ({fld(e, "icd_chapter") for e in preds if fld(e, "icd_chapter")},
                    {fld(e, "icd_chapter") for e in gts if fld(e, "icd_chapter")}),
        "ccsr":    ({fld(e, "ccsr_body_system") for e in preds if fld(e, "ccsr_body_system")},
                    {fld(e, "ccsr_body_system") for e in gts if fld(e, "ccsr_body_system")}),
        "clingrp": ({fld(e, "clinical_group") for e in preds if fld(e, "clinical_group")},
                    {fld(e, "clinical_group") for e in gts if fld(e, "clinical_group")}),
    }


def mimic_load(systems):
    """Returns (system_name -> {key: pred_sets, gt_sets per gran}, scorable_keys, vocabs)."""
    # 1. Scorable set + label vocabularies from the anchor's records
    ref = load_eval_run(systems[0][1])
    scorable_keys = sorted({(p.patient_idx, p.cutoff_idx) for p in ref.patients
                            if len([e for e in p.ground_truth[:TOP_K]
                                    if _g(e, "event_type") == "diagnosis"
                                    and _g(e, "icd_version") == "10"]) > 0})
    scorable_recs = [p for p in ref.patients if (p.patient_idx, p.cutoff_idx) in set(scorable_keys)]
    vocabs = {}
    counts = collections.Counter()
    for p in scorable_recs:
        _, cg = mimic_extract_pred_sets(p)["code"]
        for c in cg: counts[c] += 1
    vocabs["code"] = sorted(c for c, n in counts.items() if n >= MIN_SUPPORT)
    for g in ("chapter", "ccsr", "clingrp"):
        cnt = collections.Counter()
        for p in scorable_recs:
            _, cg = mimic_extract_pred_sets(p)[g]
            for lab in cg: cnt[lab] += 1
        vocabs[g] = sorted(lab for lab in cnt if cnt[lab] > 0)

    # 2. Per-system, pull predictions for scorable keys
    sysdata = {}
    key_set = set(scorable_keys)
    for name, path in systems:
        if not Path(path).exists():
            print(f"  SKIP {name}: {path} missing")
            continue
        run = load_eval_run(path)
        d = {}
        for p in run.patients:
            k = (p.patient_idx, p.cutoff_idx)
            if k not in key_set:
                continue
            d[k] = mimic_extract_pred_sets(p)
        sysdata[name] = d
        print(f"  {name:<24} N={len(d)}/{len(scorable_keys)}")
    return sysdata, scorable_keys, vocabs


def to_indicator_pair(keys, dA, dB, vocab, gran):
    """For aligned keys, return (pm_A, gm, pm_B, gm_B) where gm is system A's gt
    indicator and gm_B is system B's gt indicator. They should be identical when
    GT is the same; we keep both for robustness on the eICU window-filter case."""
    n, m = len(keys), len(vocab)
    idx_of = {l: i for i, l in enumerate(vocab)}
    pm_A = np.zeros((n, m), dtype=np.int8)
    gm_A = np.zeros((n, m), dtype=np.int8)
    pm_B = np.zeros((n, m), dtype=np.int8)
    gm_B = np.zeros((n, m), dtype=np.int8)
    for i, k in enumerate(keys):
        for label_set, mat in (
            (dA[k][gran][0], pm_A), (dA[k][gran][1], gm_A),
            (dB[k][gran][0], pm_B), (dB[k][gran][1], gm_B),
        ):
            for lab in label_set:
                j = idx_of.get(lab)
                if j is not None:
                    mat[i, j] = 1
    return pm_A, gm_A, pm_B, gm_B


def paired_delta_macro(pm_A, gm_A, pm_B, gm_B, n_boot=N_BOOT, seed=SEED):
    rng = np.random.default_rng(seed)
    n = len(pm_A)
    a0 = macro_f1_from_mats(pm_A, gm_A)
    b0 = macro_f1_from_mats(pm_B, gm_B)
    delta = a0 - b0
    deltas = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        a = macro_f1_from_mats(pm_A[idx], gm_A[idx])
        b = macro_f1_from_mats(pm_B[idx], gm_B[idx])
        deltas[i] = a - b
    return a0, b0, delta, float(np.percentile(deltas, 2.5)), float(np.percentile(deltas, 97.5))


def run_pairwise(sysdata, vocabs, anchor_name, comparators):
    """Run paired-bootstrap for anchor vs each comparator, on intersection of keys.
    Returns list of dicts."""
    anchor = sysdata[anchor_name]
    rows = []
    for cmp_name in comparators:
        if cmp_name == anchor_name or cmp_name not in sysdata:
            continue
        cmp_d = sysdata[cmp_name]
        # Intersection of keys
        keys = sorted(set(anchor.keys()) & set(cmp_d.keys()))
        if not keys:
            print(f"  {cmp_name}: no overlap with anchor — SKIP")
            continue
        row = {"anchor": anchor_name, "comparator": cmp_name, "n_intersect": len(keys)}
        sigs = []
        for g in ("code", "chapter", "ccsr", "clingrp"):
            pm_A, gm_A, pm_B, gm_B = to_indicator_pair(keys, anchor, cmp_d, vocabs[g], g)
            a, b, d, lo, hi = paired_delta_macro(pm_A, gm_A, pm_B, gm_B)
            row[f"{g}_anchor"] = a
            row[f"{g}_comparator"] = b
            row[f"{g}_delta"] = d
            row[f"{g}_ci"] = [lo, hi]
            sig = "✅" if (lo > 0 or hi < 0) else "ns"
            row[f"{g}_sig"] = sig
            sigs.append(sig)
        print(f"  {anchor_name} − {cmp_name:<22} (N={len(keys):>5}): "
              f"Code Δ={row['code_delta']:+.4f} {row['code_sig']}  "
              f"Chap Δ={row['chapter_delta']:+.4f} {row['chapter_sig']}  "
              f"CCSR Δ={row['ccsr_delta']:+.4f} {row['ccsr_sig']}  "
              f"CG Δ={row['clingrp_delta']:+.4f} {row['clingrp_sig']}")
        rows.append(row)
    return rows


def _absolute_macro(d, keys, vocab, gran, n_boot=N_BOOT, seed=SEED):
    """Point estimate and 95% bootstrap interval of one system's macro F1."""
    pm, gm, _, _ = to_indicator_pair(keys, d, d, vocab, gran)
    point = macro_f1_from_mats(pm, gm)
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(keys), len(keys))
        boots.append(macro_f1_from_mats(pm[idx], gm[idx]))
    return point, float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def main():
    sys.stdout.reconfigure(line_buffering=True)
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", action="append", required=True,
                    help="NAME=PATH; repeat. The first one is the anchor.")
    ap.add_argument("--common", action="store_true",
                    help="restrict all systems to records every system scored")
    ap.add_argument("--output", default="work/results/pairwise_macro_f1_mimic.json")
    args = ap.parse_args()

    systems = [tuple(x.split("=", 1)) for x in args.system]
    sysdata, scorable_keys, vocabs = mimic_load(systems)
    anchor = systems[0][0]
    if anchor not in sysdata:
        sys.exit(f"anchor {anchor} could not be loaded")
    if args.common:
        common = set.intersection(*(set(d) for d in sysdata.values()))
        sysdata = {n: {k: v for k, v in d.items() if k in common}
                   for n, d in sysdata.items()}
        print(f"Common records across {len(sysdata)} systems: {len(common)}")
    print(f"\nVocab sizes: Code={len(vocabs['code'])}, Chap={len(vocabs['chapter'])}, "
          f"CCSR={len(vocabs['ccsr'])}, ClinGrp={len(vocabs['clingrp'])}\n")

    absolute = {}
    for name, d in sysdata.items():
        keys = sorted(d)
        absolute[name] = {"n": len(keys)}
        cells = []
        for g in ("chapter", "ccsr", "clingrp", "code"):
            p, lo, hi = _absolute_macro(d, keys, vocabs[g], g)
            absolute[name][g] = [p, lo, hi]
            cells.append(f"{g}={p:.3f} [{lo:.3f},{hi:.3f}]")
        print(f"  {name:<28} N={len(keys):>5}  " + "  ".join(cells))
    print()

    comparators = [n for n, _ in systems if n != anchor and n in sysdata]
    rows = run_pairwise(sysdata, vocabs, anchor, comparators)
    out = {
        "dataset": "mimic_iv",
        "anchor": anchor,
        "common": bool(args.common),
        "n_scorable": len(scorable_keys),
        "vocab_sizes": {g: len(vocabs[g]) for g in vocabs},
        "n_boot": N_BOOT, "seed": SEED,
        "absolute": absolute,
        "rows": rows,
    }
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
