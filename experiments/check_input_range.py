"""check_input_range.py: does the recurrent input of a propagating hexagonal lattice stay above the turnover of the response?

Serves the check on the quadratic term of the response (Methods, Coupling; supplementary note on the input range). The response
g c + beta c^2 turns over at c = -g / (2 beta); a recurrent input below that point would raise the drive again.
Inputs: none. The smooth-edged disc (beta 1.2) is run for 2,000 tau from noise (seed 1) with the directional bias alone (m 0, bias
0.1) and with adaptation and the bias (m 2, bias 0.05), or, with --recipe, with the single recipe (weak adaptation m 0.5, bias 0.1).
The most negative input c over the whole sheet in the last 1,000 tau is reported against -g / (2 beta).
Outputs: check_input_range.json (or check_input_range_recipe.json with --recipe) in OUT_DIR, and text on standard output.
Commands:
    python experiments/check_input_range.py
    python experiments/check_input_range.py --recipe
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import paths  # noqa: E402  (repository paths)
import json
import numpy as np
import torch
import opensheet as O
import sys
RECIPE = "--recipe" in sys.argv
out = {}
for name, m, tilt in ((("weak fatigue and bias", 0.5, 0.1),) if RECIPE else (("bias alone", 0.0, 0.1), ("fatigue and bias", 2.0, 0.05))):
    S = O.Sheet(200, 60, tilt, 13.0, shape="smooth", geom="disc")
    N, dev, taper = S.N, O.DEV, S.taper
    Ja = m / 50.0; g = 1.10 + Ja; beta = 1.2
    torch.manual_seed(1)
    u = 0.1 * torch.randn(1, N, N, device=dev) * taper; ad = torch.zeros_like(u); dt = 0.1; cmin = 0.0
    for s in range(20000):
        c = S.conv(u)
        if s * dt >= 1000:
            cmin = min(cmin, float(c.min()))
        u = u + dt * (-u + taper * torch.tanh(g * c + beta * c * c - Ja * ad)) + 0.02 * dt ** 0.5 * torch.randn_like(u) * taper
        ad = ad + (dt / 50.0) * (u - ad)
    out[name] = dict(min_input=round(cmin, 4), turnover=round(-g / (2 * beta), 4), g=g)
    print(name, out[name], flush=True)
json.dump(out, open(paths.out("check_input_range_recipe.json" if RECIPE else "check_input_range.json"), "w"))
