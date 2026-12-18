"""Figure S2: which way of driving activity around the manifold samples each attractor fairly.

Serves Figure S2 (supplement page S2; STAR Methods, "Sampling the attractor"). Noise that is independent across the roughly
40,000 cells cannot move a pattern that spans the sheet, so the activity is driven instead. Rows are sampling methods applied
identically to every network: random starts alone (settle_many, 4,000 starts), random-direction pushes (settle_push), the states after
release from a push, and a gentle push (0.4 units). Columns are networks: the translation average of the learned torus (ground truth: a
torus), the learned torus, the learned band ring, the ring of lattices and the coupling of the sheet (ground truth: no low-dimensional
structure). Each cell is a UMAP embedding of the first six principal components, coloured by phase, with the Betti numbers and the
coverage of the phase torus or circle.
Inputs: data/records/fig2push/fig2an_<cloud>.json and .npz (written by analysis/fig2_analysis.py) and the clouds' own .json (coverage).
Environment variable: FOCAL_AMP (amplitude of focal stimulation, default 3; not used by the methods drawn).
Outputs: out/figS_methods.png, .pdf and .log.
Command that produced the paper's figure: python figures/figS02_sampling.py
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import paths  # noqa: E402  (repository paths)
import os, json
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa
import figstyle as F

SRC = os.path.join(paths.RECORDS, "fig2push")
METHODS = [("random starts", "settle_many_{t}_{w}_4000", "{t}_{w}_4000"), ("push (0.8 units)", "push_{t}_{w}_d0.8", "push_{t}_{w}_d0.8"),
           ("pushes, states\nafter release", "push_{t}_{w}_d0.8_rel", "push_{t}_{w}_d0.8_rel"), ("gentle push\n(0.4 units)", "push_{t}_{w}_d0.4", "push_{t}_{w}_d0.4")]
NETS = [("torus, translation\naverage", "L15hex_s21", "Wbar"), ("learned torus", "L15hex_s21", "W"), ("learned ring", "L15bandR_s21", "W"),
        ("ring of lattices", "L15hex_s31", "W"), ("coupling of\nthe sheet", "L15hex_s31", "K")]
AMP = os.environ.get("FOCAL_AMP", "3")
FS = 9.5
plt.rcParams.update({"font.size": FS})
W_MM, H_MM = 160.0, 150.0
fig = plt.figure(figsize=(F.mm(W_MM), F.mm(H_MM)))
log = ["figS_methods.log (figures/figS02_sampling.py)"]


def box(x, y, w, h):
    return [x / W_MM, 1 - (y + h) / H_MM, w / W_MM, h / H_MM]


for j, (lab, t, w) in enumerate(NETS):
    fig.text((30 + j * 26 + 13) / W_MM, 1 - 1.0 / H_MM, lab, ha="center", va="top", fontsize=FS, linespacing=1.05)
for i, (mlab, cloud, an) in enumerate(METHODS):
    y0 = 10 + i * 35
    fig.text(1.0 / W_MM, 1 - (y0 + 15) / H_MM, mlab, ha="left", va="center", fontsize=FS)
    for j, (lab, t, w) in enumerate(NETS):
        name = an.format(t=t, w=w, A=AMP); cj = os.path.join(SRC, cloud.format(t=t, w=w, A=AMP) + ".json")
        if "4000" in name and not os.path.exists(os.path.join(SRC, f"fig2an_{name}.json")):   # random starts: 1,000 where 4,000 were not run
            name = name.replace("4000", "1000")
        aj, az = os.path.join(SRC, f"fig2an_{name}.json"), os.path.join(SRC, f"fig2an_{name}.npz")
        x0 = 30 + j * 26
        if not (os.path.exists(aj) and os.path.exists(az)):
            fig.text((x0 + 13) / W_MM, 1 - (y0 + 15) / H_MM, "not run", ha="center", va="center", fontsize=FS, color="#AAAAAA")
            continue
        J = json.load(open(aj)); Z = np.load(az); U = Z["umap"]; ph = Z["ph"]
        ax = fig.add_axes(box(x0, y0, 26, 26), projection="3d")
        col = ph[:, 0] if (ph.size and w != "K") else None
        ax.scatter(U[:, 0], U[:, 1], U[:, 2], c=col if col is not None else "#999999", cmap="twilight" if col is not None else None,
                   s=0.4, alpha=0.6, linewidths=0)
        ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([]); ax.view_init(elev=60, azim=90)            # the view of Figure 2B
        for a_ in (ax.xaxis, ax.yaxis, ax.zaxis):
            a_.pane.set_visible(False); a_.line.set_color((0, 0, 0, 0))
        cov = json.load(open(cj)).get("coverage") if os.path.exists(cj) else None
        b = J["betti"]
        fig.text((x0 + 13) / W_MM, 1 - (y0 + 27.5) / H_MM, f"{b[0]}, {b[1]}, {b[2]}" + (f"; {cov:.2f}" if cov is not None else ""),
                 ha="center", va="top", fontsize=FS)
        log.append(f"{mlab} / {lab.replace(chr(10), ' ')}: Betti {b}, coverage {cov}, PCA {J['var_ratio'][:6]}, n {J['n']}")
F.save(fig, "figS_methods", log)
