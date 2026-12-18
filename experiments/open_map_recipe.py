"""open_map_recipe.py: the pattern map of Figure 1B run with the full single-recipe dynamics, adaptation and the directional bias.

Serves Figure 1B and 1D and Methods, Pattern formation without plasticity. The map of open_map_gpu.py is run with the single recipe
(weak adaptation m 0.5: tau_a 50 tau, J_a 0.01; and a directional bias of 0.1 units at 13 deg) instead of on the static sheet, and
classified from the final interior after 1,000 tau. Everything else is as in the Figure 1B map (open_map_gpu.py map on the smooth-edged
disc, SHEET_M 60): seeds 1 to 10 batched, noise, start, dt 0.1, loop gains measured from the adapted threshold (the drive uses
g + J_a, as in every recipe run), response asymmetries beta, and final 140 x 140 interiors classed by open_patterns.classify.
Arguments: <tag> <beta,beta,...> [<g,g,...>]; the default gains are 1.02, 1.05, 1.1, 1.2, 1.4 and 1.6, and 0.9 to 4 were used for the
extended map (open_map_recipe_ext.json, which holds the gains 0.9, 0.98, 1.8, 2, 2.5, 3 and 4 at five betas; the gains 1.02 to 1.6 are in
open_map_recipe_allseeds.npz).
Inputs: none. Output: open_map_recipe_<tag>.json in OUT_DIR.
The command that wrote open_map_recipe_ext.json (35 entries: 7 gains at 5 betas) is
    python experiments/open_map_recipe.py ext 0,0.15,0.3,0.6,1.2 0.9,0.98,1.8,2,2.5,3,4
The command line that wrote open_map_recipe_allseeds.npz was not saved.
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import paths  # noqa: E402  (repository paths)
import os, sys, json, time
os.environ.setdefault("SHEET_GEOM", "disc"); os.environ.setdefault("SHEET_SHAPE", "smooth"); os.environ.setdefault("SHEET_M", "60")
import numpy as np
import opensheet as O
from open_patterns import classify
from open_map_gpu import run_batch

OUT_DIR = paths.OUT_DIR; os.makedirs(OUT_DIR, exist_ok=True)

if __name__ == "__main__":
    tag, betas = sys.argv[1], [float(v) for v in sys.argv[2].split(",")]
    gains = [float(v) for v in sys.argv[3].split(",")] if len(sys.argv) > 3 else [1.02, 1.05, 1.1, 1.2, 1.4, 1.6]
    t0 = time.time()
    out = []
    for beta in betas:
        for g in gains:
            X, _ = run_batch(200, 60, g, beta, list(range(1, 11)), m=0.5, taua=50.0, tilt=0.1, angle=13.0)
            cells = []
            for i, x in enumerate(X):
                cls, info = classify(x, O.LAM)
                cells.append(dict(seed=i + 1, cls=cls, info=info))
            counts = {c: sum(1 for r in cells if r["cls"] == c) for c in ("none", "bands", "honeycomb", "other")}
            top = max(counts, key=counts.get)
            rep = next(i for i, r in enumerate(cells) if r["cls"] == top)    # first seed in the majority class, for the figure
            out.append(dict(g=g, beta=beta, m=0.5, tilt=0.1, angle=13.0, counts=counts, seeds=cells, snap=X[0].astype(np.float16).tolist(),
                            rep_seed=rep + 1, rep_snap=X[rep].astype(np.float16).tolist()))
            print(f"beta {beta} g {g}: {counts} ({(time.time() - t0) / 60:.1f} min)", flush=True)
            json.dump(out, open(os.path.join(OUT_DIR, f"open_map_recipe_{tag}.json"), "w"))
    print(f"done in {(time.time() - t0) / 60:.1f} min", flush=True)
