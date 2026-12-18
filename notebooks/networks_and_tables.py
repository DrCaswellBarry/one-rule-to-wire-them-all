# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
# ---

# %% [markdown]
# # Networks and tables. Recounting the learned networks and rebuilding Tables S1 and S4
#
# **What this notebook does.** It recounts, from the saved records and without any simulation, the numbers the Results give for the
# learned networks, and rebuilds Tables S1 and S4 from the run records.
#
# 1. **Rings and tori.** Of the 20 networks learned from bands, how many are classed as rings by the criteria fixed before the
#    confirmatory runs (18 of 20), and of the 40 learned from lattices how many are tori (25 of 40), with Wilson 95% intervals.
# 2. **Torus topology.** Of the 25 tori, how many also have the Betti numbers of a torus, b1 = 2 and b2 = 1, in the standard analysis
#    (21 of 25).
# 3. **Direction of propagation.** The tori and non-tori among the 40 lattices by the angle between the propagation of the lattice and
#    its nearest line of symmetry: none of eight within 2 degrees, three of five between 2.9 and 3.5 degrees, and 22 of 27 further from
#    every line.
# 4. **Tables.** `figures/tables_S1_S4.py` rebuilds Table S1 (262 learning runs, one row each, from the `open_learn_*`, `open_test_*` and
#    `open_drive2d_*` records) and Table S4 (the topology of the 60 networks, from `tableS4_topology_all.csv`); the workbook is compared
#    cell by cell with the one in `expected/`.
#
# **Criteria.** A band network was a ring if its drag tracking gain was at least 0.85 and the occupancy of the 24 phase bins by its 400
# settled states at rest, relative to uniform sampling, was at least 0.8 (the `fixed criteria` column of Table S4); a lattice network was a torus if its weaker tracking gain was at least 0.9 and its coverage
# relative to the input at least 0.8. The criteria were written and hashed before the confirmatory runs (`data/criteria/`).
#
# **Not recounted here.** The classes themselves come from the saved tests of each network (`open_test_*`, `open_drive2d_*`). Running
# those tests needs the learned weights, which are not deposited, and the topology of the 60 clouds needs the pushed clouds (`analysis/
# table_s4/`, RECIPES.md); this notebook recounts from their saved outputs.

# %%
import os, sys
for _p in ([os.path.dirname(os.path.abspath(__file__))] if "__file__" in globals() else []) + [os.getcwd(), os.path.join(os.getcwd(), "notebooks")]:
    if os.path.exists(os.path.join(_p, "nbcommon.py")):
        sys.path.insert(0, _p)
        break
from nbcommon import *          # REPO, OUT, need, run_script, paths
import csv, json
import numpy as np
print("repository:", REPO, "| output:", OUT)

# %% [markdown]
# ## 1. Rings and tori among the 60 networks (Table S4)

# %%
need(RECORDS / "tableS4_topology_all.csv", what="Table S4")


def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return round(float(c - h), 3), round(float(c + h), 3)


rows = list(csv.DictReader(open(RECORDS / "tableS4_topology_all.csv")))
bands = [r for r in rows if r["network"].startswith("bands")]
lattices = [r for r in rows if r["network"].startswith("lattice")]
print(len(bands), "band networks,", len(lattices), "lattice networks")
rings = [r for r in bands if r["fixed criteria"] == "ring"]
tori = [r for r in lattices if r["fixed criteria"] == "torus"]
print(f"rings: {len(rings)} of {len(bands)}, Wilson 95% {wilson(len(rings), len(bands))}")
print(f"tori:  {len(tori)} of {len(lattices)}, Wilson 95% {wilson(len(tori), len(lattices))}")
assert (len(bands), len(rings)) == (20, 18) and (len(lattices), len(tori)) == (40, 25)
assert wilson(18, 20) == (0.699, 0.972) and wilson(25, 40) == (0.470, 0.758)

# %% [markdown]
# ## 2. Torus topology in the standard analysis

# %%
torus_topology = [r for r in tori if r["Standard"].replace(" ", "") == "2,1"]
print(f"tori with b1 = 2 and b2 = 1 in the standard analysis: {len(torus_topology)} of {len(tori)}")
print("tori whose standard counts differ:", [(r["network"], r["Standard"]) for r in tori if r["Standard"].replace(" ", "") != "2,1"])
assert (len(torus_topology), len(tori)) == (21, 25)
ring_topology = [r for r in bands if r["Standard"].replace(" ", "") == "1,0"]
print(f"band networks with the ring counts b1 = 1, b2 = 0: {len(ring_topology)} of {len(bands)}")

# %% [markdown]
# ## 3. Tori by the direction of propagation
# The column `propagation from the nearest line (deg)` of Table S4 (stored in the record under its original name, `travel from nearest
# line (deg)`) is the median angle between the propagation of the lattice during learning and the nearest line of symmetry of the
# lattice, which repeat every 30 degrees.

# %%
COL = "travel from nearest line (deg)"
angle = {r["network"]: float(r[COL]) for r in lattices if r[COL] not in ("", None)}
is_torus = {r["network"]: r["fixed criteria"] == "torus" for r in lattices}
groups = {"within 2 degrees": [n for n, a in angle.items() if a <= 2.0],
          "2.9 to 3.5 degrees": [n for n, a in angle.items() if 2.0 < a <= 3.5],
          "further than 3.5 degrees": [n for n, a in angle.items() if a > 3.5]}
for name, members in groups.items():
    k = sum(is_torus[n] for n in members)
    print(f"{name}: {k} tori of {len(members)}")
assert [(sum(is_torus[n] for n in m), len(m)) for m in groups.values()] == [(0, 8), (3, 5), (22, 27)]

# %% [markdown]
# ## 4. Rebuild Tables S1 and S4 and compare them with the tables of the paper
# `figures/tables_S1_S4.py` reads every `open_learn_*`, `open_test_*` and `open_drive2d_*` record that Table S1 draws on (it needs
# `openpyxl`) and writes `Tables S1 and S4.xlsx` to the output folder. The comparison is cell by cell.

# %%
if not have("openpyxl"):
    sys.exit("openpyxl is not installed (it is in requirements.txt): Tables S1 and S4 cannot be rebuilt")
from openpyxl import load_workbook
with Timer() as t:
    run_script(REPO / "figures" / "tables_S1_S4.py")
new = load_workbook(OUT / "Tables S1 and S4.xlsx"); ref = load_workbook(EXPECTED / "Tables S1 and S4.xlsx")
differ, total = [], 0
for ws in new.worksheets:
    wr = ref[ws.title]
    for r in range(1, max(ws.max_row, wr.max_row) + 1):
        for c in range(1, max(ws.max_column, wr.max_column) + 1):
            total += 1
            if ws.cell(r, c).value != wr.cell(r, c).value:
                differ.append((ws.title, r, c))
print(f"{new['Table S1'].max_row - 3} runs in Table S1, {new['Table S4'].max_row - 3} networks in Table S4; "
      f"{len(differ)} of {total} cells differ from expected/Tables S1 and S4.xlsx ({t.dt:.0f} s)")
assert not differ, differ[:5]
