"""Simulated data sets for the parametric bootstrap under the dog account.

Simulated data sets for the parametric bootstrap under the dog account (a surround that does not recover, a Mexican hat with the shape
of the coupling of the sheet; Methods, Rival accounts of the published curves). Each curve is taken at its best fit in `r1_fits.json`
and simulated through `rivals_sim.py` (the wavelength of each field is drawn from the spectrum of the profile, `rivals_sim.dog_wavelength`).
The design and pool size are those of `t2_pools.py`; the paper used N = 1,000.

Input: `fig4_rivals/r1_fits.json`. Output: `pool_<curve>_dog.npz` in OUT_DIR/fig4_rivals/pools.
Command (from the repository root):
    python analysis/rivals/t2_pools_dog.py <heys|gu1|gu2> 1000
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import paths  # noqa: E402  (repository paths)
import sys, os, time, json
import numpy as np
import rivals_common as C
import rivals_sim as sim

if __name__ == "__main__":
    cname, N = sys.argv[1], int(sys.argv[2])
    F = json.load(open(C.rec_path("r1_fits.json")))
    f = F[cname]["fits"]["dog"]
    SEED0 = dict(heys=11_000_000, gu1=12_000_000, gu2=13_000_000)[cname] + 400_000
    acc = sim.acc_dict("dog", f["par"], f["g"])
    t = time.time()
    R = sim.run_pool(cname, acc, N, SEED0, workers=4)
    np.savez_compressed(C.out_path(os.path.join("pools", f"pool_{cname}_dog.npz")), account="dog", par=f["par"], g=f["g"], **R)
    print(f"{cname} dog: {N} data sets at s {f['par']}, g {f['g']} in {time.time() - t:.0f} s; pairs {R['npairs'].mean():.0f}; all-pair mean {np.nanmean(R['base']):.4f}", flush=True)
