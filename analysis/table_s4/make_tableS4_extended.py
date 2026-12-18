"""Table S4 extended by the further lattice networks (seeds 41 to 60).

Table S4 extended by the further lattice networks (seeds 41 to 60), learned and analysed exactly as the 20 confirmatory lattices (seeds
21 to 40) (Table S4; Figure 2D; Methods, Dimensionality and topology).

One row per network, grouped by outcome under the fixed criteria; each cell gives the numbers of loops and cavities (b1, b2); the
"stable" column says whether the class (torus (2, 1), ring (1, 0), other) is the same in the eight analysis settings: standard, 4, 8
and 10 principal components, 400 states, and cuts of 0.2, 0.3 and 0.4. Rows: the 5 relearned band networks, the 20 first lattices, and
every further lattice with data (a row may have blank cells while its analyses are incomplete).

Inputs (OLD holds the files behind the first version of Table S4; NEW holds the results for the further lattices):
  OLD/topo_d04_mini.jsonl, topo_d04_air.jsonl, topo_d04_examples.jsonl, topo_d04_final.jsonl   standard topology (`topo_rescore.py`)
  OLD/sweep_all_out.jsonl   varied settings (`sweep_dir.py`)     OLD/topo_sweep_mini.jsonl   pushes 0.2 and 0.6 (7 networks only)
  OLD/mobility_all.txt      two-axis mobility                    OLD/L15_analysis.json       fixed criteria and propagation from the line
  OLD/travel_winding_L15hex.json   smallest winding
  NEW/topo_d04_new.jsonl, sweep_new_out.jsonl, mobility_new.txt, travel_winding_L15hex_new.json, L15_analysis_new.json
The NEW files are in `data/records/table_s4/`. Of the OLD files, `topo_d04_mini`, `topo_d04_air`, `topo_d04_examples`, `topo_d04_final` and
`sweep_all_out` are in `data/records/topology/`, and `mobility_all.txt` and `L15_analysis.json` in `data/records/`; `OLD` is one folder, so
copy them together to run the script. `topo_sweep_mini.jsonl` and `travel_winding_L15hex.json` are not in this repository, so the script
cannot be rerun here. The environment variable ML_ROOT moves the folder that holds `old_inputs/` and the NEW files.
Outputs (default: `table_s4/` in OUT_DIR, so that the deposited records are not overwritten): `tableS4_topology_extended.csv` (the format of Table S4), `tableS4_topology_extended_counts.csv` (per
network: settings with (2, 1), with extra loops b1 >= 3, with fewer loops b1 <= 1) and `tableS4_topology_extended_summary.txt` (one line
per class and a list of the networks with extra loops).
Command (from the repository root):
    python analysis/table_s4/make_tableS4_extended.py --old <folder of the OLD files> --new data/records/table_s4 [--out DIR]   (the first two settings are the defaults when `old_inputs/` is next to the NEW files)
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import paths  # noqa: E402  (repository paths)
import os, re, json, csv, math, argparse

ROOT = os.environ.get("ML_ROOT") or os.path.join(paths.RECORDS, "table_s4")
ap = argparse.ArgumentParser()
ap.add_argument("--old", default=os.path.join(ROOT, "old_inputs"))
ap.add_argument("--new", default=ROOT)
ap.add_argument("--out", default=None)
args = ap.parse_args()
OLD, NEW = args.old, args.new
OUTDIR = args.out or os.path.join(paths.OUT_DIR, "table_s4")
os.makedirs(OUTDIR, exist_ok=True)


def lines_of(path):
    return [l for l in open(path) if l.strip().startswith("{")] if os.path.exists(path) else []


tagf = lambda fn: fn.replace("push_", "").replace("_W_d0.4.npz", "")
std = {}
for fn in [os.path.join(OLD, f) for f in ("topo_d04_mini.jsonl", "topo_d04_air.jsonl", "topo_d04_examples.jsonl", "topo_d04_final.jsonl")] + [os.path.join(NEW, "topo_d04_new.jsonl")]:
    for line in lines_of(fn):
        r = json.loads(line)
        if r["file"].endswith("_W_d0.4.npz"):
            std[tagf(r["file"])] = r["betti"][1:]
sweep = {}
for fn in (os.path.join(OLD, "sweep_all_out.jsonl"), os.path.join(NEW, "sweep_new_out.jsonl")):
    for line in lines_of(fn):
        r = json.loads(line)
        sweep[(tagf(r["file"]), r["npc"], r["m"])] = r["b1b2_by_r"]
push = {}
for line in lines_of(os.path.join(OLD, "topo_sweep_mini.jsonl")):
    r = json.loads(line); m_ = re.match(r"push_(.+)_W_d([\d.]+)\.npz", r["file"])
    push[(m_.group(1), m_.group(2))] = r["betti"][1:]
mob = {}
for fn in (os.path.join(OLD, "mobility_all.txt"), os.path.join(NEW, "mobility_new.txt")):
    if os.path.exists(fn):
        for line in open(fn):
            m_ = re.match(r"(L15hex_s\d+)_?\s+.*index\s+([\d.]+)", line.strip())
            if m_:
                mob[m_.group(1)] = float(m_.group(2))
WIND = {}
for fn in (os.path.join(OLD, "travel_winding_L15hex.json"), os.path.join(NEW, "travel_winding_L15hex_new.json")):
    if os.path.exists(fn):
        WIND.update(json.load(open(fn)))
OUT, NEWTAGS = {}, set()
for fn, is_new in ((os.path.join(OLD, "L15_analysis.json"), False), (os.path.join(NEW, "L15_analysis_new.json"), True)):
    if os.path.exists(fn):
        for r in json.load(open(fn))["honeycombs"]:
            t = f"L15hex_s{r['seed']}"
            if is_new:
                NEWTAGS.add(t)
            OUT[t] = r
NAME = {"torus": "torus", "intermediate": "between", "ring of honeycombs": "ring of lattices", None: "pending"}
order = {"torus": 0, "intermediate": 1, "ring of honeycombs": 2, None: 3}

rows = []
for s in range(21, 26):
    rows.append((f"L15bandR_s{s}", "bands", "ring", None, None, False))
have = [t for t in OUT if OUT[t].get("outcome") or t in std or any(k[0] == t for k in sweep)]
winding_of = lambda t: WIND[t]["min_winding_median"] if t in WIND else None
lat = sorted(have, key=lambda t: (order[OUT[t].get("outcome")], -(winding_of(t) if winding_of(t) is not None else -1e9)))
for t in lat:
    rows.append((t, "lattice", NAME[OUT[t].get("outcome")], winding_of(t), OUT[t].get("travel_from_line_median"), t in NEWTAGS))

COLS = [("std", "Standard"), ("pc4", "4 PCs"), ("pc8", "8 PCs"), ("pc10", "10 PCs"), ("m400", "400 states"),
        ("r0.2", "cut 0.2"), ("r0.3", "cut 0.3"), ("r0.4", "cut 0.4"), ("p0.2", "push 0.2"), ("p0.6", "push 0.6")]
SETTINGS = ["std", "pc4", "pc8", "pc10", "m400", "r0.2", "r0.3", "r0.4"]


def cell(tag, key):
    if key == "std":
        return std.get(tag)
    if key.startswith("pc"):
        v = sweep.get((tag, int(key[2:]), 600)); return v["0.25"] if v else None
    if key == "m400":
        v = sweep.get((tag, 6, 400)); return v["0.25"] if v else None
    if key.startswith("r"):
        v = sweep.get((tag, 6, 600)); return v[key[1:]] if v else None
    if key.startswith("p"):
        return push.get((tag, key[1:]))


cls = lambda b: None if b is None else ("torus" if list(b) == [2, 1] else ("ring" if list(b) == [1, 0] else "other"))
table = []
for tag, kind, fixed, wind, line, is_new in rows:
    vals = {k: cell(tag, k) for k, _ in COLS}
    avail = [k for k in SETTINGS if vals[k] is not None]
    analysis = [cls(vals[k]) for k in avail]
    stable = ("yes" if len(set(analysis)) == 1 else "no") if len(avail) == len(SETTINGS) else f"incomplete ({len(avail)} of {len(SETTINGS)})"
    seed = tag.split("_s")[1]
    table.append(dict(tag=tag, label=f"{'bands' if kind == 'bands' else 'lattice'} {seed}", kind=kind, fixed=fixed, wind=wind, line=line, mob=mob.get(tag),
                      vals=vals, stable=stable, avail=avail, is_new=is_new))

with open(os.path.join(OUTDIR, "tableS4_topology_extended.csv"), "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["network", "fixed criteria", "smallest winding", "travel from nearest line (deg)", "two-axis mobility"] + [c for _, c in COLS] + ["stable"])
    for r in table:
        w.writerow([r["label"], r["fixed"], "" if r["wind"] is None else f"{r['wind']:.1f}", "" if r["line"] is None else f"{r['line']:.1f}",
                    "" if r["mob"] is None else f"{r['mob']:.2f}"] +
                   ["" if r["vals"][k] is None else f"{r['vals'][k][0]}, {r['vals'][k][1]}" for k, _ in COLS] + [r["stable"]])

# ---------------------------------------------------------------- per network counts over the eight analysis settings
SETNAME = dict(COLS)
REF_B1 = {"torus": 2, "between": 2, "ring of lattices": 1, "ring": 1, "pending": 2}      # loops of the class pattern: torus (2, 1), ring (1, 0)
for r in table:
    b = {k: r["vals"][k] for k in r["avail"]}
    ref = REF_B1[r["fixed"]]
    r["n_torus"] = sum(1 for v in b.values() if list(v) == [2, 1])
    r["n_ring"] = sum(1 for v in b.values() if list(v) == [1, 0])
    r["extra_set"] = [SETNAME[k] for k, v in b.items() if v[0] > ref]          # more loops than the pattern of the class (tori: b1 >= 3)
    r["fewer_set"] = [SETNAME[k] for k, v in b.items() if v[0] < ref]          # fewer loops (tori: b1 <= 1; rings: none)
    r["n_extra"], r["n_fewer"] = len(r["extra_set"]), len(r["fewer_set"])
    r["complete"] = len(r["avail"]) == len(SETTINGS)
with open(os.path.join(OUTDIR, "tableS4_topology_extended_counts.csv"), "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["network", "set", "fixed criteria", "settings available (of 8)", "(2, 1)", "(1, 0)", "more loops than the class pattern (tori b1>=3, rings b1>=2)",
                "fewer loops than the class pattern (tori b1<=1, rings b1=0)", "settings with more loops", "settings with fewer loops"])
    for r in table:
        w.writerow([r["label"], "new" if r["is_new"] else "old", r["fixed"], len(r["avail"]), r["n_torus"], r["n_ring"], r["n_extra"], r["n_fewer"],
                    "; ".join(r["extra_set"]), "; ".join(r["fewer_set"])])


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n; den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, c - h), min(1.0, c + h))


pct = lambda k, n: f"{100 * k / n:.0f}%" if n else "-"
ci = lambda k, n: "{:.0f}-{:.0f}%".format(*(100 * x for x in wilson(k, n))) if n else "-"
lines = ["tableS4_topology_extended_summary.txt (make_tableS4_extended.py)",
         "Eight analysis settings: standard, 4 / 8 / 10 principal components, 400 states, cut 0.2 / 0.3 / 0.4 (push 0.2 and 0.6 are not counted).",
         "'extra loops' = more loops than the class pattern in a setting (b1 >= 3 for tori and 'between', b1 >= 2 for rings); 'fewer loops' = fewer (b1 <= 1, rings b1 = 0).",
         "Only networks with all eight settings are counted. 'current Table S4' = the 20 lattices of seeds 21-40 and the five relearned bands; new = lattices of seeds 41-60.", ""]
for fixed, kind, ref in (("torus", "lattice", "(2, 1)"), ("between", "lattice", "(2, 1)"), ("ring of lattices", "lattice", "(1, 0)"), ("ring", "bands", "(1, 0)")):
    grp = [r for r in table if r["fixed"] == fixed and r["kind"] == kind]
    oldlab = "current Table S4 (relearned bands, seeds 21-25)" if kind == "bands" else "current Table S4 (seeds 21-40)"
    for lab, sel in ((oldlab, [r for r in grp if not r["is_new"]]), ("new (seeds 41-60)", [r for r in grp if r["is_new"]]), ("pooled", grp)):
        comp = [r for r in sel if r["complete"]]
        if not sel or (lab == "pooled" and not any(r["is_new"] for r in grp)):
            continue
        key = "n_torus" if ref == "(2, 1)" else "n_ring"
        allref = [r for r in comp if r[key] == 8]; extra = [r for r in comp if r["n_extra"] > 0]; fewer = [r for r in comp if r["n_fewer"] > 0]
        cells_extra = sum(r["n_extra"] for r in comp)
        ext = ", ".join(f"{r['label']} {r['n_extra']}/8" for r in sorted(extra, key=lambda r: -r["n_extra"]))
        lines.append(f"{fixed}{' (bands)' if kind == 'bands' else ''}, {lab}: {len(sel)} networks, {len(comp)} complete; {ref} in all 8 settings: {len(allref)}/{len(comp)} "
                     f"({pct(len(allref), len(comp))}, Wilson 95% {ci(len(allref), len(comp))}); extra loops in at least one setting: {len(extra)}/{len(comp)} "
                     f"({pct(len(extra), len(comp))}, {ci(len(extra), len(comp))}), {cells_extra} of {8 * len(comp)} network-settings"
                     + (f"; those networks, settings with extra loops: {ext}" if extra else "") + f"; fewer loops in at least one setting: {len(fewer)}/{len(comp)}")
    lines.append("")
open(os.path.join(OUTDIR, "tableS4_topology_extended_summary.txt"), "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
print(f"wrote {OUTDIR}/tableS4_topology_extended.csv ({len(table)} rows), _counts.csv, _summary.txt")
