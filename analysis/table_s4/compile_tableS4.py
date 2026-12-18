"""Table S4 and the grid of Figure 2D with every learned network.

Table S4 and Figure 2D with every learned network: the 20 relearned band networks and the 40 lattice networks (Methods, Dimensionality
and topology).

The extended table of the lattice networks and the first five relearned bands (`make_tableS4_extended.py`) is completed with the 15
further relearned band networks (`L15bandR_s26` to `s40`; run on two machines, whose results are in `band15air/` and `wm_band15/`).
The script writes the table with one row per network and draws the grid of Figure 2D (number of loops against number of cavities).

Inputs, in `data/records/`:
  table_s4/tableS4_topology_extended.csv   bands 21 to 25 and lattices 21 to 60, every setting (from `make_tableS4_extended.py`)
  band15air/ and wm_band15/   for each added band network: topo/topo_L15bandR_s<k>.jsonl (standard setting, `topo_rescore.py`),
                              sweep_band15_*.jsonl (varied settings, `sweep_dir.py`), open_test_L15bandR_s<k>.json (fixed criteria)
Outputs, in OUT_DIR:
  tableS4_topology_all.csv   one row per network, with the columns of the extended table (band rows have no winding, propagation or
                             mobility; the column names keep the older word "travel")
  fig3C_v3_betti_grid.png/.pdf   the grid of Figure 2D (the file name keeps its older stem)
  compile_tableS4.log        counts per class, for the text
Command (from the repository root):
    python analysis/table_s4/compile_tableS4.py
CANNOT BE RUN FROM THIS DEPOSIT: the topology files of the 15 added band networks (`topo_L15bandR_s26` to `s40` and the `sweep_band15_*`
files) are not included, and the script stops without writing when they are missing (it would otherwise write a table of 45 networks,
which `paths.rec()` would then prefer to the deposited table of 60). With those files in `band15air/` and `wm_band15/` it gives the
deposited table.
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import paths  # noqa: E402  (repository paths)
import os, sys, json, csv, glob
import numpy as np
HERE = paths.OUT_DIR
import fig3_design as D                                         # noqa: E402  (house style, Page)
D.OUT = HERE
plt, F = D.plt, D.F
from matplotlib.patches import Rectangle                            # noqa: E402
from matplotlib.lines import Line2D                                  # noqa: E402
FS, FS_TICK = D.FS, D.FS_TICK
RING, TORUS, GREYP = D.RING, D.TORUS, "#9A9A9A"
LOG = ["compile_tableS4.log"]
COLS = ["Standard", "4 PCs", "8 PCs", "10 PCs", "400 states", "cut 0.2", "cut 0.3", "cut 0.4"]
SWEEP_COL = {(4, 600, "0.25"): "4 PCs", (8, 600, "0.25"): "8 PCs", (10, 600, "0.25"): "10 PCs", (6, 400, "0.25"): "400 states",
             (6, 600, "0.2"): "cut 0.2", (6, 600, "0.3"): "cut 0.3", (6, 600, "0.4"): "cut 0.4"}

# ------------------------------------------------------------------------------------------------ the extended table
rows = list(csv.DictReader(open(paths.rec("table_s4", "tableS4_topology_extended.csv"))))
header = list(rows[0].keys())
have = {r["network"] for r in rows}

# ------------------------------------------------------------------------------------------------ new band networks
def band_dirs():
    return [paths.rec("band15air"), paths.rec("wm_band15")]


def band_class(T):
    w, dw = T.get("W_settle", {}), T.get("W_drag", {})
    gw, occ = dw.get("tracking_gain_median"), w.get("coverage_ratio")
    if gw is None or occ is None:
        return "", gw, occ
    return ("ring" if (gw >= 0.85 and occ >= 0.8) else "pinned" if (gw < 0.5 or occ < 0.3) else "intermediate"), gw, occ


new_bands = []
for s in range(26, 41):
    tag = f"L15bandR_s{s}"
    std = test = None; sweeps = {}
    for d in band_dirs():
        f = os.path.join(d, "topo", f"topo_{tag}.jsonl")
        if os.path.exists(f):
            std = json.loads([l for l in open(f) if l.strip().startswith("{")][-1])
        f = os.path.join(d, f"open_test_{tag}.json")
        if os.path.exists(f):
            test = json.load(open(f))
        for sf in glob.glob(os.path.join(d, "sweep_band15_*.jsonl")):
            for l in open(sf):
                if not l.strip().startswith("{"):
                    continue
                r = json.loads(l)
                if r["file"] == f"push_{tag}_W_d0.4.npz":
                    for rr in ("0.2", "0.25", "0.3", "0.4"):
                        col = SWEEP_COL.get((r["npc"], r["m"], rr))
                        if col:
                            b = r["b1b2_by_r"][rr]; sweeps[col] = f"{b[0]}, {b[1]}"
    if std is None:
        LOG.append(f"{tag}: no standard topology yet")
        continue
    cls, gw, occ = band_class(test) if test else ("", None, None)
    row = {h: "" for h in header}
    row.update({"network": f"bands {s}", "fixed criteria": cls, "Standard": f"{std['betti'][1]}, {std['betti'][2]}"})
    row.update(sweeps)
    vals = [row[c] for c in COLS if row.get(c)]
    kinds = {("ring" if v == "1, 0" else "torus" if v == "2, 1" else "other") for v in vals}
    row["stable"] = "yes" if len(vals) == 8 and len(kinds) == 1 else ("no" if len(vals) == 8 else "")
    new_bands.append(row)
    LOG.append(f"{tag}: standard {row['Standard']}, class {cls or 'not tested yet'} (drag gain {gw}, rest occupancy {occ}), settings {len(vals)}/8")

if len(new_bands) < 15:
    sys.exit(f"compile_tableS4.py: only {len(new_bands)} of the 15 added band networks have topology files, so the table would have "
             f"{len(rows) + len(new_bands)} networks instead of 60. The topology files of L15bandR_s26 to s40 are not in this folder; "
             "the deposited tableS4_topology_all.csv is the finished table. Nothing was written.")
allrows = [r for r in rows if r["network"].startswith("bands")] + new_bands + [r for r in rows if r["network"].startswith("lattice")]
with open(paths.out("tableS4_topology_all.csv"), "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=header); w.writeheader(); w.writerows(allrows)


# ------------------------------------------------------------------------------------------------ counts for the text
def b(r):
    return tuple(int(x) for x in r["Standard"].split(","))


def summary(sel, name):
    R = [r for r in allrows if sel(r)]
    c = {}
    for r in R:
        c[b(r)] = c.get(b(r), 0) + 1
    LOG.append(f"{name}: {len(R)} networks; standard (b1, b2): " + ", ".join(f"{k}: {v}" for k, v in sorted(c.items(), key=lambda kv: -kv[1])))
    return R


B = summary(lambda r: r["network"].startswith("bands"), "bands")
T = summary(lambda r: r["network"].startswith("lattice") and r["fixed criteria"] == "torus", "lattices classed torus")
O = summary(lambda r: r["network"].startswith("lattice") and r["fixed criteria"] != "torus", "lattices of the other classes")
n33 = [r["network"] for r in allrows if b(r)[0] >= 3 and b(r)[1] >= 3]
LOG.append(f"standard analysis, networks with >= 3 loops and >= 3 cavities: {n33 or 'none'}")
for c in COLS[1:]:
    m = [r["network"] + f" {r[c]}" for r in allrows if r.get(c) and all(int(x) >= 3 for x in r[c].split(","))]
    if m:
        LOG.append(f"{c}: >= (3, 3): {m}")


# ------------------------------------------------------------------------------------------------ the grid
def colour(r):
    if r["network"].startswith("bands"):
        return RING
    return TORUS if r["fixed criteria"] == "torus" else GREYP


P = D.Page(118.0, 52.0)
P.letter("C")
ax = P.ax(17.0, 4.0, 54.0, 36.0)
nx, ny = 6, 4                                        # loops 0..4 and 5 or more; cavities 0..3
ax.set_xlim(-0.5, nx - 0.5); ax.set_ylim(-0.5, ny - 0.5)
for x in np.arange(-0.5, nx): ax.axvline(x, color="#E6E6E6", lw=0.6, zorder=0)
for y in np.arange(-0.5, ny): ax.axhline(y, color="#E6E6E6", lw=0.6, zorder=0)
for (bx, by), col, lab in (((1, 0), RING, "ring"), ((2, 1), TORUS, "torus"), ((3, 3), "#555555", "3-torus")):
    ax.add_patch(Rectangle((bx - 0.5, by - 0.5), 1, 1, fc=col, alpha=0.10, ec="none", zorder=0.5))
    ax.add_patch(Rectangle((bx - 0.5, by - 0.5), 1, 1, fc="none", ec=col, lw=1.0, zorder=0.6))
    ax.text(bx, by + (0.30 if lab == "3-torus" else 0.42), lab, ha="center", va="top", fontsize=7.3 if lab == "3-torus" else FS_TICK, color=col, zorder=3)
cells = {}
for r in allrows:
    b1, b2 = b(r)
    cells.setdefault((min(b1, 5), min(b2, 3)), []).append(r)
order = {RING: 0, TORUS: 1, GREYP: 2}
for (bx, by), items in cells.items():
    items = sorted(items, key=lambda r: order[colour(r)])
    n = len(items)
    per = 6 if n > 12 else 5 if n > 4 else n
    rows_ = (n + per - 1) // per
    dx, dy = 0.145, 0.135
    top = by + 0.02 if (bx, by) in ((1, 0), (2, 1)) else by + (rows_ - 1) * dy / 2
    for i, r in enumerate(items):
        rr, cc = divmod(i, per)
        k = min(per, n - rr * per)
        ax.plot(bx + (cc - (k - 1) / 2) * dx, top - rr * dy, "o", ms=3.1, mfc=colour(r), mec="none", zorder=4)
    LOG.append(f"cell ({bx}{'+' if bx == 5 else ''}, {by}): {n}: " + ", ".join(r["network"] for r in items))
ax.set_xticks(range(nx)); ax.set_xticklabels(["0", "1", "2", "3", "4", "5+"]); ax.set_yticks(range(ny))
ax.set_xlabel("Number of loops (Betti number b$_1$)"); ax.set_ylabel("Number of cavities\n(Betti number b$_2$)", linespacing=1.0)
ax.tick_params(length=0)
for s_ in ax.spines.values(): s_.set_visible(False)
kx, ky = 76.0, 8.0
for i, (col, lab) in enumerate(((RING, f"learned from bands ({len(B)})"), (TORUS, f"learned from a lattice,\nclassed as a torus ({len(T)})"),
                                (GREYP, f"learned from a lattice,\nother classes ({len(O)})"))):
    y = ky + i * 7.0
    P.fig.add_artist(Line2D([(kx + 1.2) / P.W], [1 - y / P.H], marker="o", ms=3.6, mfc=col, mec="none", transform=P.fig.transFigure))
    P.text(kx + 3.2, y, lab, ha="left", va="top" if "\n" in lab else "center", fontsize=FS_TICK, linespacing=1.0)
P.save("fig3C_v3_betti_grid")
open(os.path.join(HERE, "compile_tableS4.log"), "w").write("\n".join(LOG) + "\n")
print("\n".join(LOG))
