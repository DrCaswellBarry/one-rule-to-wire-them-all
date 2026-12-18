"""Tables S1 and S4 of the paper as one spreadsheet (two sheets), built from the saved run records.

Serves Table S1 (the learning runs on the open sheet reported in the paper, with their parameters and test results) and Table S4 (the
topology of every learned network under every setting of the analysis). The attractor shape is classified by the gentle-push topology
of Table S4 and Figure 2D. Table S1 leaves out the twelve runs on an irregular sheet that lack both normalisations (input scaling and
homeostasis) and no other reported run. The propagation column is blank for irregular sheets and is read from the unwhitened
cross-correlation for the three runs with feedback during learning (L15hexfb_s21 to s23). Table S4 is built from
tableS4_topology_all.csv.
Inputs: the run records in data/records/ (open_learn_*.json, open_test_*.json, open_drive2d_*.json in the record folders mini_more,
band15air, wm_band15 and jitter_results), fb_travel_xcorr.json and tableS4_topology_all.csv.
Output: out/Tables S1 and S4.xlsx, which matches the paper's workbook (expected/Tables S1 and S4.xlsx) in every cell.
Command that produced the paper's tables: python figures/tables_S1_S4.py
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import paths  # noqa: E402  (repository paths)
import glob, json, os, csv
from decimal import Decimal, ROUND_HALF_UP
import numpy as np
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment

R = paths.RECORDS
DIRS = [R, os.path.join(R, "jitter_results", "mini"), os.path.join(R, "jitter_results", "wm"), os.path.join(R, "mini_more"),
        os.path.join(R, "band15air"), os.path.join(R, "wm_band15")]


def keep(tag, d):
    if tag.startswith(("smoke", "oalign", "osmoke", "ospeed", "dsmoke", "dsmk")):
        return False
    if tag.startswith(("JIThex", "JITband")):                         # irregular-sheet runs without input scaling: not reported
        return False
    if d.endswith(("mini", "wm")) and "jitter_results" in d:      # irregular-sheet runs: regular control and self-normalised only
        return tag.startswith("JIT2") and ("_j0_" in tag or "_hsh" in tag)
    return True


FB_XC = json.load(open(paths.rec("fb_travel_xcorr.json")))
FB_XC = {k: v for k, v in FB_XC.items() if k.startswith("L15hexfb_")}
rows, seen, dropped = [], set(), []
for D in DIRS:
    for f in sorted(glob.glob(os.path.join(D, "open_learn_*.json"))):
        tag = os.path.basename(f)[len("open_learn_"):-len(".json")]
        if tag in seen or not keep(tag, D):
            continue
        d = json.load(open(f))
        if "args" not in d:
            continue
        a = d["args"]
        if a.get("six", 0) or a.get("aniso", 0):
            continue
        if (a.get("jitter", 0) or 0) > 0 and not (a.get("hscale") and (a.get("homeo") or 0) > 0):   # irregular sheet without both normalisations
            dropped.append(tag)
            continue
        seen.add(tag)
        ck = d.get("checkpoints", [])
        jit = a.get("jitter", 0.0) or 0.0
        dev = (np.median([c["dev_to_line"] for c in ck]) if ck else np.nan) if jit == 0 else np.nan
        if tag in FB_XC:                                                  # feedback runs: unwhitened cross-correlation
            dev = float(np.median([r["dev_xcorr"] for r in FB_XC[tag] if r["speed_xcorr"] > 0.005]))
        hb = a.get("beta_mix") is not None or a.get("beta_sd") is not None          # per-cell beta map
        if hb:
            dev = np.nan
            beta_cell = (f"1.2 in {a['beta_mix'] * 100:.0f}% of cells, {a['beta']:g} in the rest" if a.get("beta_mix") is not None
                         else f"{a['beta']:g}, s.d. {a['beta_sd']:g} across cells") + f" (map seed {a.get('beta_seed')})"
        row = dict(tag=tag, sheet=f"{a.get('geom', 'square')}, {a.get('shape', 'cos')} {a['M']}, {a.get('L', 200)}", beta=a["beta"], m=a["m"],
                   tilt=(f"{a['tilt']} at {a['angle']:g}°" if a['tilt'] else "0") + (f", direction redrawn every {a['dir_every']:,.0f} τ (R {a['dir_R']:g})" if a.get("dir_R") is not None and a["dir_R"] < 1 else ""),
                   jitter=(f"{jit:g}" + (" + input scaling" if a.get("hscale") else "") + (f" + homeostasis (τh {a.get('tauh', 1000):,.0f} τ)" if a.get('homeo') else "")),
                   start=(f"lattice at {a['init_angle']:g}°" if a.get('init_angle') is not None else "noise"), tauw=int(a["tauw"]), T=int(a["T"]),
                   seed=a.get("seed"), q=d["final_q"], dev=dev, beta_cell=(beta_cell if hb else None))
        t = os.path.join(D, f"open_test_{tag}.json")
        if os.path.exists(t):
            e = json.load(open(t))
            if "W_settle" in e:
                row.update(starts=e.get("args", {}).get("starts"), occ=e["W_settle"]["coverage_ratio"], occ_bar=e["Wbar_settle"]["coverage_ratio"], betti=e["W_settle"].get("betti"),
                           betti_ph=e["W_settle"].get("betti_phase"), drag=e.get("W_drag", {}).get("tracking_gain_median"))
        dv = os.path.join(D, f"open_drive2d_{tag}.json")
        if os.path.exists(dv):
            e = json.load(open(dv)); rw = e.get("results", {}).get("W", {}); rb = e.get("results", {}).get("Wbar", {})
            if rw.get("tracking_gain_k1"):
                wg = min(float(np.median(rw["tracking_gain_k1"])), float(np.median(rw["tracking_gain_k2"])))
                bg = min(float(np.median(rb["tracking_gain_k1"])), float(np.median(rb["tracking_gain_k2"]))) if rb.get("tracking_gain_k1") else None
                row.update(drive=wg, drive_bar=bg, bins=rw.get("phase_bins_visited"), bins_in=rw.get("template_bins_visited"), drive_T=e.get("args", {}).get("T"))
        rows.append(row)
rows.sort(key=lambda r: r["tag"])
EXCLUDED_IRREGULAR = {"jitt005", "jitt02", "jitt02t03", "jitt05", "jittft02", "jittft05t01", "hjitt02", "hjitt02t02", "hjitL_band", "hjitL_hex",
             "rjit_band_j0.05", "rjit_band_j0.1"}
assert set(dropped) == EXCLUDED_IRREGULAR and len(dropped) == 12, f"dropped runs differ from the excluded irregular-sheet runs: {sorted(set(dropped) ^ EXCLUDED_IRREGULAR)}"


def fmt(v, s="{:.3g}"):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return ""
    if s == "{:.2f}":
        return str(Decimal(str(v)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))
    if s == "{:.1f}":
        return str(Decimal(str(float(v))).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))
    return s.format(v)


S1_TITLE = "Table S1. The learning runs on the open sheet reported here, with their parameters and test results (generated by make_supp_tables_v7.py from the run records)"
S1_NOTE = ('Sheet: geometry, edge profile and its width in units, and the width of the full-strength interior in units. Propagation to the nearest line is the median over the checkpoints of the run (every 2,000, 5,000, or 10,000 τ); it is not meaningful for bands, whose propagation along their stripes is invisible, and it is left blank for runs on an irregular sheet (off-grid jitter above 0), where the logged propagation, measured by a whitened phase correlation, reads close to zero although the pattern propagated (STAR Methods, ‘Learning on an irregular matrix’). Runs stopped early (hexagonal lattices moved by adaptation and the bias from noise, and adaptation alone) are not listed; their checkpoints, parsed from their logs, are in open_learn_stopped_runs.json, and the runs with feedback during learning (Figure S6N and S6O) are L15hexfb_s21 to L15hexfb_s23, whose propagation is read instead from the unwhitened cross-correlation of the same snapshots (STAR Methods, ‘Feedback during learning’). Tracking gain is the released-drag test.')   # the legend of Table S1
S1_HEAD = ["Run", "Sheet (geometry, edge, width)", "Start", "β", "m", "Bias", "Off-grid jitter", "τw", "T", "Seed", "Final q", "Propagation to nearest line (median °)",
           "Test starts", "W occupancy (W̄)", "Tracking gain", "Drive: weaker gain (W̄)",
           "Drive: bins visited (input's); duration"]


def s1_cells(r):
    drive_cell = (fmt(r.get('drive'), '{:.2f}') + (' (' + fmt(r.get('drive_bar'), '{:.2f}') + ')' if r.get('drive_bar') is not None else '')) if r.get('drive') is not None else ''
    bins_cell = (fmt(r.get('bins'), '{:.2f}') + (' (' + fmt(r.get('bins_in'), '{:.2f}') + ')' if r.get('bins_in') is not None else '')
                 + ('; {:,.0f} τ'.format(r['drive_T']) if r.get('drive_T') else '')) if r.get('bins') is not None else ''
    starts = f"{r.get('starts', '') or ''}{' (Betti unreliable)' if r.get('starts') == 128 else ''}"
    occ = f"{fmt(r.get('occ'), '{:.2f}')}{' (' + fmt(r.get('occ_bar'), '{:.2f}') + ')' if r.get('occ_bar') is not None else ''}"
    return [r['tag'], r['sheet'], r['start'], (r['beta_cell'] if r.get('beta_cell') else float(f"{r['beta']:g}")), float(f"{r['m']:g}"), r['tilt'], r['jitter'], f"{r['tauw']:,}", f"{r['T']:,}",
            r['seed'], fmt(r['q']), fmt(r['dev'], '{:.1f}'), starts, occ, fmt(r.get('drag'), '{:.2f}'), drive_cell, bins_cell]


S4_TITLE = "Table S4. The topology of every learned network under the settings of the analysis and the pushes that were varied."
S4_NOTE = 'For the 20 band and 40 lattice networks of Figure 2D. Each cell gives the numbers of loops and cavities (b1, b2) found by persistent homology, shaded blue for a torus (2, 1), vermilion for a ring (1, 0) and grey otherwise. Standard, the first six principal components, 600 states and a cut of a quarter of the longest loop (20 shuffles; Figure 2D); 4, 8 or 10 components, 400 states, and cuts of 0.2, 0.3 or 0.4 of the longest loop were each varied alone (10 shuffles); push 0.2 and 0.6, a push of 0.2 or 0.6 units in place of 0.4 (seven networks). Fixed criteria, the class by the criteria fixed in advance (STAR Methods, ‘Quantification and statistical analysis’), bands 21 to 25, not tested after relearning, taking the class of the confirmatory networks of the same seeds (all rings); smallest winding, the median over plasticity windows (τw) of the fewest cycles through which a wave of the lattice, or the phase difference of two of its waves, turned within one window; from line, the median angle between the direction of propagation and the nearest line of symmetry; mobility, the two-axis mobility (STAR Methods). Stable, the same class (ring, torus, or neither) under every setting of the analysis, pushes excluded, so that a network whose counts changed without ever forming a ring or a torus was stable. Every loop and cavity that outlived the cut was counted, however close to it.'   # the legend of Table S4

wb = Workbook()
ws = wb.active; ws.title = "Table S1"
ws.append([S1_TITLE]); ws["A1"].font = Font(bold=True)
ws.append([S1_NOTE]); ws["A2"].alignment = Alignment(wrap_text=False)
ws.append(S1_HEAD)
for c in ws[3]:
    c.font = Font(bold=True)
for r in rows:
    ws.append(s1_cells(r))
ws.freeze_panes = "B4"
for col, w in zip("ABCDEFGHIJKLMNOPQ", (26, 22, 14, 5, 5, 16, 30, 9, 10, 6, 10, 14, 14, 14, 10, 14, 22)):
    ws.column_dimensions[col].width = w

ws4 = wb.create_sheet("Table S4")
ws4.append([S4_TITLE]); ws4["A1"].font = Font(bold=True)
ws4.append([S4_NOTE])
src = list(csv.DictReader(open(paths.rec("tableS4_topology_all.csv"))))
head = list(src[0].keys())
ws4.append([{"travel from nearest line (deg)": "propagation from nearest line (deg)"}.get(h, h) for h in head])      # the record keeps its old column name (travel)
for c in ws4[3]:
    c.font = Font(bold=True)
FILL = {"2, 1": PatternFill("solid", fgColor="BFD9EC"), "1, 0": PatternFill("solid", fgColor="F3CDB4")}
GREY = PatternFill("solid", fgColor="E3E3E3")
betti_cols = {"Standard", "4 PCs", "8 PCs", "10 PCs", "400 states", "cut 0.2", "cut 0.3", "cut 0.4", "push 0.2", "push 0.6"}
for r in src:
    ws4.append([r[h] for h in head])
    for j, h in enumerate(head):
        if h in betti_cols and r[h]:
            ws4.cell(row=ws4.max_row, column=j + 1).fill = FILL.get(r[h], GREY)
ws4.freeze_panes = "B4"
ws4.column_dimensions["A"].width = 14
for j in range(2, len(head) + 1):
    ws4.column_dimensions[ws4.cell(row=3, column=j).column_letter].width = 12
out = paths.out("Tables S1 and S4.xlsx")
wb.save(out)
irr = [r["tag"] for r in rows if r["jitter"] != "0"]
print(f"{out}: Table S1 {len(rows)} runs ({len(irr)} on an irregular sheet, propagation blank: {irr}); Table S4 {len(src)} networks")
print(f"dropped (irregular sheet without both normalisations, {len(dropped)}): {sorted(dropped)}")
print("new runs present:", sorted(t for t in seen if t.startswith(("JIT2", "L15bandR_s2", "L15bandR_s3", "L15bandR_s4", "L15hex_s4", "L15hex_s5", "L15hex_s60"))))

