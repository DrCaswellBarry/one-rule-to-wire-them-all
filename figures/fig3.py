"""Figure 3: panels A and B (a saved image) joined to panel C (the onset of the pattern), redrawn from the saved ramp records.

Serves Figure 3 of the paper (Results, "Properties of the sheet determine which attractor forms and how complex it can be", and STAR Methods, "Onset of patterning"). How it is made:
  top    rows 0 to 734 of the saved image records/fig3_AB.png, which holds panels A and B. They are not redrawn here; fig3_AB_draw.py
         redraws them from the saved records, with small differences (see README.md).
  bottom the onset page, redrawn by fig3_onset_panel.make_D2 (inputs ramp_panel.json, read through fig3_design.e_load, and
         ramp_snaps.npz) with LETTER_MAP="D=C" (figstyle.py), so that the panel carries the letter C.
  check  `python figures/fig3.py check` renders the same page with its original letter D and compares it with rows 1409 onward of
         fig3_AB.png, which contains an earlier copy of the onset page.
Inputs: data/records/fig3_AB.png, ramp_panel.json, ramp_snaps.npz (written by experiments/ramp_panel.py and experiments/ramp_snaps.py).
Outputs: out/fig3.png, out/fig3.pdf (raster, 300 dpi), out/make_fig3.log and out/work/fig3C_onset_v22.png (the onset page).
Command that produced the paper's figure: python figures/fig3.py
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import paths  # noqa: E402  (repository paths)
import os, sys
MODE = sys.argv[1] if len(sys.argv) > 1 else "final"
if MODE != "check":
    os.environ["LETTER_MAP"] = "D=C"                               # must precede the import of figstyle (via fig3_design)
HERE = paths.OUT_DIR; WORK = os.path.join(HERE, "work"); os.makedirs(WORK, exist_ok=True)
import numpy as np
from PIL import Image
import fig3_design as D                                        # house style of Figure 3 (Page, e_load); imports figstyle
import fig3_onset_panel as CD                                         # at import it loads ramp_snaps.npz
D.OUT = WORK                                                        # fig3_onset_panel sets D.OUT at import; write only to the work folder
LOG = ["make_fig3.log (figures/fig3.py)"]

up12, dn12, up0, dn0 = D.e_load()
stem = "fig3C_onset_v22" if MODE != "check" else "fig3D_onset_check"
CD.make_D2(up12, dn12, up0, dn0, name=stem)
LOG += [l for l in D.LOG if l.startswith(("E:", "D snapshot", "wrote"))]

v21 = Image.open(paths.rec("fig3_AB.png")).convert("RGB")
page = Image.open(os.path.join(WORK, stem + ".png")).convert("RGB")
if MODE == "check":
    old = np.asarray(v21.crop((0, 1409, page.size[0], 1409 + page.size[1]))).astype(int)
    new = np.asarray(page).astype(int)
    d = np.abs(old - new).max(axis=2)
    print(f"check: re-rendered page {page.size} against fig3_AB rows 1409-{1409 + page.size[1] - 1}: pixels differing by more than 8 "
          f"levels: {(d > 8).sum()} of {d.size}; max difference {d.max()}")
    sys.exit(0)

top = v21.crop((0, 0, v21.size[0], 735))
GAP = 30
W = max(top.size[0], page.size[0]); H = top.size[1] + GAP + page.size[1]
out = Image.new("RGB", (W, H), "white"); out.paste(top, (0, 0)); out.paste(page, (0, top.size[1] + GAP))
png = os.path.join(HERE, "fig3.png"); pdf = os.path.join(HERE, "fig3.pdf")
out.save(png, dpi=(300, 300)); out.save(pdf, "PDF", resolution=300.0)
LOG.append(f"top: fig3_AB.png rows 0-734 (panels A and B, unchanged); gap {GAP} px; onset page {page.size[0]} x {page.size[1]} px relettered C")
LOG.append(f"output: fig3.png {W} x {H} px at 300 dpi = {W / 300 * 25.4:.1f} x {H / 300 * 25.4:.1f} mm; fig3.pdf (raster, 300 dpi)")
open(os.path.join(HERE, "make_fig3.log"), "w").write("\n".join(LOG) + "\n")
print("\n".join(LOG))
