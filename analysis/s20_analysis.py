"""Outcome class of each learning run of the 20-seed sets, by the criteria fixed in advance (Table S1; Figure S3).

Outcome class of each learning run of the 20-seed sets (Table S1; Figure S3; Methods, Learning runs; the criteria in `data/criteria/`).

The runs use the single recipe (weak adaptation m = 0.5, bias 0.1 units at 13 degrees) and are classed by the criteria fixed before
any test result was read (`PRESPECIFIED_CRITERIA_<prefix>.md`). The script reads `open_learn_<prefix>{band,hex}_s<k>.json`,
`open_test_<prefix>{band,hex}_s<k>.json` and `open_drive2d_<prefix>hex_s<k>.json`, and reports per seed and in total the outcome class,
the Wilson 95% intervals, the within-seed comparison of the learned connectivity W with its translation average W_bar (Wilcoxon
signed-rank test; bootstrap 95% interval on the median difference) and whether q <= 0.006 predicted the torus outcome. The final
block collects the numbers quoted in the text.

The push ratio reported here (`push_ratio`, from the `W_shift` entries of `open_test`) is the older push measure, superseded by
`analysis/push_remeasure.py`; the paper uses the latter.

The default prefix, s20 (seeds 1 to 20), is the first set; the paper's confirmatory set is `--prefix L15` (seeds 21 to 40).
Outputs: `<prefix>_analysis.json` in OUT_DIR (or the file given by `--out`), and the tables on stdout.
Commands (from the repository root):
    python analysis/s20_analysis.py --prefix s20
    python analysis/s20_analysis.py --prefix L15
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import paths  # noqa: E402  (repository paths)
import json, math, os, argparse
import numpy as np
from scipy.stats import wilcoxon, norm



def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n; den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (round(max(0.0, c - h), 3), round(min(1.0, c + h), 3))


def boot_median_ci(d, n=10000, seed=1):
    rng = np.random.default_rng(seed); d = np.asarray(d, float)
    meds = [np.median(rng.choice(d, len(d))) for _ in range(n)]
    return (round(float(np.percentile(meds, 2.5)), 4), round(float(np.percentile(meds, 97.5)), 4))


def load(name):
    return json.load(open(paths.rec(name))) if os.path.exists(paths.rec(name)) else None


ap = argparse.ArgumentParser()
ap.add_argument("--prefix", default="s20", help="run set: s20 (seeds 1 to 20) or L15 (longer learning, seeds 21 to 40)")
ap.add_argument("--seeds", default="", help="comma-separated hexagonal-lattice seeds (default: 1 to 20 for s20, 21 to 40 otherwise)")
ap.add_argument("--band_seeds", default=None, help="comma-separated band seeds (default: as --seeds; empty string for none)")
ap.add_argument("--out", default="", help="output JSON (default <prefix>_analysis.json)")
args_ = ap.parse_args()
PFX = args_.prefix
SEEDS = [int(x) for x in args_.seeds.split(",")] if args_.seeds else (range(1, 21) if PFX == "s20" else range(21, 41))
BSEEDS = SEEDS if args_.band_seeds is None else [int(x) for x in args_.band_seeds.split(",") if x]
OUTN = args_.out or paths.out(f"{PFX}_analysis.json")
out = dict(criteria=f"PRESPECIFIED_CRITERIA_{PFX}.md", bands=[], honeycombs=[])
# ---------------------------------------------------------------- hexagonal lattices (the keys of the record keep the older word)
for s in SEEDS:
    L = load(f"open_learn_{PFX}hex_s{s}.json"); D = load(f"open_drive2d_{PFX}hex_s{s}.json"); T = load(f"open_test_{PFX}hex_s{s}.json")
    rec = dict(seed=s, q=round(L["final_q"], 5) if L else None)
    if L:
        c = L["checkpoints"][-1]; rec.update(orientation=c["orientation"], travel_from_line=c["dev_to_line"])
        dl = [k["dev_to_line"] for k in L["checkpoints"] if k.get("dev_to_line") is not None]
        rec["travel_from_line_median"] = round(float(np.median(dl)), 2) if dl else None
    if D and "W" in D["results"]:
        r = D["results"]["W"]; rb = D["results"].get("Wbar", {})
        g1, g2 = float(np.median(r["tracking_gain_k1"])), float(np.median(r["tracking_gain_k2"]))
        weak = min(g1, g2)
        T_run = D["args"].get("T", 2000.0)
        rec["drive_T"] = T_run
        # the input's own coverage of the same bins, from the same samples (first start, every 2 tau); every 6,000-tau record carries it
        inp = r.get("template_bins_visited")
        cov_rel = r["phase_bins_visited"] / inp if inp else None
        rec.update(weaker_gain=round(weak, 4), coverage=r["phase_bins_visited"], input_coverage=inp,
                   coverage_rel=round(cov_rel, 3) if cov_rel is not None else None,
                   betti_driven=r["betti_phases"], input_betti=r.get("template_betti_phases"), following_fraction=r.get("following_fraction"))
        if rb:
            rec["weaker_gain_Wbar"] = round(min(float(np.median(rb["tracking_gain_k1"])), float(np.median(rb["tracking_gain_k2"]))), 4)
            rec["coverage_Wbar"] = rb.get("phase_bins_visited")
            rec["coverage_rel_Wbar"] = round(rb["phase_bins_visited"] / inp, 3) if (inp and rb.get("phase_bins_visited") is not None) else None
        if T_run != 6000.0:
            # not classified: the pre-specified drive is 6,000 tau
            rec["deviation"] = f"drive ran {T_run:g} tau; protocol 6,000 tau"
        else:
            cls = "torus" if (weak >= 0.9 and cov_rel is not None and cov_rel >= 0.8) else ("ring of honeycombs" if weak < 0.5 else "intermediate")
            rec["outcome"] = cls
            # the other reading of the coverage criterion: the share of the input's own bins that the driven state also visited
            ov = r.get("template_overlap")
            rec["input_overlap"] = ov
            if ov is not None:
                cls_ov = "torus" if (weak >= 0.9 and ov >= 0.8) else ("ring of honeycombs" if weak < 0.5 else "intermediate")
                rec["outcome_by_overlap"] = cls_ov
                rec["readings_agree"] = bool(cls_ov == cls)
            if rec["q"] is not None:
                rec["q_predicts_correctly"] = bool((rec["q"] <= 0.006) == (cls == "torus"))
    if T:
        w, b = T.get("W_settle", {}), T.get("Wbar_settle", {})
        rec.update(rest_occupancy=w.get("coverage_ratio"), rest_occupancy_Wbar=b.get("coverage_ratio"))
        sw, sb = T.get("W_shift", {}), T.get("Wbar_shift", {})
        if sw and sb and sb.get("speed_median"):
            rec["push_ratio"] = round(sw["speed_median"] / sb["speed_median"], 4)       # older push measure (see the docstring)
    out["honeycombs"].append(rec)
# ---------------------------------------------------------------- bands
for s in BSEEDS:
    L = load(f"open_learn_{PFX}band_s{s}.json"); T = load(f"open_test_{PFX}band_s{s}.json")
    rec = dict(seed=s, q=round(L["final_q"], 5) if L else None)
    if L:
        rec["coherence"] = L["checkpoints"][-1]["coherence"]
    if T:
        w, b = T.get("W_settle", {}), T.get("Wbar_settle", {})
        dw, db = T.get("W_drag", {}), T.get("Wbar_drag", {})
        sw, sb = T.get("W_shift", {}), T.get("Wbar_shift", {})
        if sw and sb and sb.get("speed_median"):
            rec["push_ratio"] = round(sw["speed_median"] / sb["speed_median"], 4)
        gw = dw.get("tracking_gain_median"); gb = db.get("tracking_gain_median")
        occ = w.get("coverage_ratio")
        rec.update(drag_gain=gw, drag_gain_Wbar=gb, rest_occupancy=occ, rest_occupancy_Wbar=b.get("coverage_ratio"), classes=w.get("classes"))
        if gw is not None and occ is not None:
            rec["outcome"] = "ring" if (gw >= 0.85 and occ >= 0.8) else ("pinned" if (gw < 0.5 or occ < 0.3) else "intermediate")
    out["bands"].append(rec)


def summarise(rows, classes):
    done = [r for r in rows if "outcome" in r]
    res = dict(n_tested=len(done))
    for c in classes:
        k = sum(r["outcome"] == c for r in done)
        res[c] = dict(k=k, wilson=wilson(k, len(done)))
    return res


out["summary_honeycombs"] = summarise(out["honeycombs"], ("torus", "ring of honeycombs", "intermediate"))
out["summary_bands"] = summarise(out["bands"], ("ring", "pinned", "intermediate"))
hz = [r for r in out["honeycombs"] if "q_predicts_correctly" in r]
out["q_threshold_prediction"] = dict(correct=sum(r["q_predicts_correctly"] for r in hz), n=len(hz))
pairs = [(r["weaker_gain"], r["weaker_gain_Wbar"]) for r in out["honeycombs"] if "weaker_gain" in r and "weaker_gain_Wbar" in r]
if len(pairs) >= 5:
    d = [a - b for a, b in pairs]
    out["W_vs_Wbar_drive"] = dict(n=len(d), median_diff=round(float(np.median(d)), 4), ci95=boot_median_ci(d),
                                  wilcoxon_p=round(float(wilcoxon(d).pvalue), 4) if any(abs(x) > 0 for x in d) else None)
pairs = [(r["drag_gain"], r["drag_gain_Wbar"]) for r in out["bands"] if r.get("drag_gain") is not None and r.get("drag_gain_Wbar") is not None]
if len(pairs) >= 5:
    d = [a - b for a, b in pairs]
    out["W_vs_Wbar_drag_bands"] = dict(n=len(d), median_diff=round(float(np.median(d)), 4), ci95=boot_median_ci(d),
                                       wilcoxon_p=round(float(wilcoxon(d).pvalue), 4) if any(abs(x) > 0 for x in d) else None)
for key in ("honeycombs", "bands"):
    qs = [r["q"] for r in out[key] if r.get("q") is not None]
    if qs:
        out[f"q_{key}"] = dict(n=len(qs), median=round(float(np.median(qs)), 5), min=round(min(qs), 5), max=round(max(qs), 5))
json.dump(out, open(OUTN, "w"), indent=1)
for key in ("summary_honeycombs", "summary_bands", "q_threshold_prediction", "W_vs_Wbar_drive", "W_vs_Wbar_drag_bands", "q_honeycombs", "q_bands"):
    print(key, out.get(key))
for r in out["honeycombs"]:
    print("hex", r)
for r in out["bands"]:
    print("band", r)


# ---------------------------------------------------------------- numbers quoted in the text
def med(xs):
    xs = [x for x in xs if x is not None]
    return (round(float(np.median(xs)), 4), round(min(xs), 4), round(max(xs), 4), len(xs)) if xs else None
tx = {}
B = out["bands"]; H = out["honeycombs"]
tx["bands_q_median_min_max_n"] = med([r.get("q") for r in B])
rings = [r for r in B if r.get("outcome") == "ring"]
tx["bands_ring_k_n_wilson"] = (len(rings), out["summary_bands"]["n_tested"], out["summary_bands"]["ring"]["wilson"])
tx["bands_occ_W"] = med([r.get("rest_occupancy") for r in B]); tx["bands_occ_Wbar"] = med([r.get("rest_occupancy_Wbar") for r in B])
tx["bands_drag_W"] = med([r.get("drag_gain") for r in B]); tx["bands_drag_Wbar"] = med([r.get("drag_gain_Wbar") for r in B])
tx["bands_push_ratio"] = med([r.get("push_ratio") for r in B])
tx["bands_not_ring"] = [(r["seed"], r.get("outcome"), r.get("q"), r.get("coherence")) for r in B if r.get("outcome") not in (None, "ring")]
tori = [r for r in H if r.get("outcome") == "torus"]
tx["hex_torus_k_n_wilson"] = (len(tori), out["summary_honeycombs"]["n_tested"], out["summary_honeycombs"]["torus"]["wilson"])
tx["hex_not_torus"] = [(r["seed"], r.get("outcome"), r.get("q"), r.get("weaker_gain"), r.get("coverage_rel"), r.get("orientation")) for r in H if r.get("outcome") not in (None, "torus")]
tx["tori_q"] = med([r.get("q") for r in tori])
tx["tori_weaker_gain_W"] = med([r.get("weaker_gain") for r in tori]); tx["tori_weaker_gain_Wbar"] = med([r.get("weaker_gain_Wbar") for r in tori])
tx["tori_coverage_rel"] = med([r.get("coverage_rel") for r in tori]); tx["tori_input_coverage"] = med([r.get("input_coverage") for r in tori])
tx["tori_rest_occ_W"] = med([r.get("rest_occupancy") for r in tori]); tx["tori_rest_occ_Wbar"] = med([r.get("rest_occupancy_Wbar") for r in tori])
tx["tori_push_ratio"] = med([r.get("push_ratio") for r in tori])
tx["q_threshold_correct"] = out["q_threshold_prediction"]
def fold(o):
    rr = (13.0 - o) % 60.0
    return 60.0 - rr if rr > 30.0 else rr
tx["hex_bias_to_k1_folded"] = sorted([(round(fold(r["orientation"]), 2), r["seed"], r.get("q"), r.get("outcome")) for r in H if r.get("orientation") is not None])
out["text_numbers"] = tx
json.dump(out, open(OUTN, "w"), indent=1)
print("\nTEXT NUMBERS")
for k, v in tx.items():
    print(" ", k, v)
