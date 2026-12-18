"""Compact tables from the summary of a two-length-scale run (Figure S8F to S8L).

Compact tables from the `summary.json` of a two-length-scale run folder (Figure S8F to S8L; Methods, Two length scales).

Per start kind and (loop gain, beta): for each seed, the label and the share of windows with 4 or more waves on the dominant ring; and
the modal count and the shares of 1, 2, 3 and 4 or more waves by the measure of `pattern_complexity_local.py` (ring 1, ungated).

Input: the run folder written by `experiments/two_scale/q2s_run.py` (its `summary.json`). Output: tables on stdout.
Command (from the repository root):
    python analysis/two_scale/q2s_tables.py <run folder> [--kinds noise,q12] [--thr 0.5]
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import paths  # noqa: E402  (repository paths)
import json
import sys
import argparse

p = argparse.ArgumentParser()
p.add_argument("res")
p.add_argument("--kinds", default="")
p.add_argument("--thr", type=float, default=0.5)
a = p.parse_args()
S = json.load(open(f"{a.res}/summary.json"))
kinds = a.kinds.split(",") if a.kinds else list(dict.fromkeys(s["kind"] for s in S))
conds = sorted({(s["g"], s["beta"]) for s in S})
for k in kinds:
    print(f"--- start {k}")
    for (g, b) in conds:
        row = [s for s in S if s["kind"] == k and s["g"] == g and s["beta"] == b]
        if not row:
            continue
        txt = "  |  ".join(f"s{s['seed']}: {s['label']:11s} ge4 {s.get('ndom_ge4', 0):.2f} dom2 {s.get('dom2', 0):.2f} both {s.get('both', 0):.2f} n1r {[round(s['n1_raw'][str(i)] if str(i) in s['n1_raw'] else s['n1_raw'][i], 2) for i in (1, 2, 3, 4)]}" for s in row if s.get("nwin"))
        print(f"  g {g:<5} beta {b:<4} {txt}")
tot = {}
for s in S:
    if not s.get("nwin"):
        continue
    d = tot.setdefault(s["kind"], [0, 0])
    d[1] += 1
    d[0] += s.get("ndom_ge4", 0) >= a.thr
print(f"persisted as >=4 waves in >= {a.thr:.0%} of windows (dominant ring), per start kind:", {k: f"{v[0]}/{v[1]}" for k, v in tot.items()})
