"""Simulated data sets for the parametric bootstrap under the first four accounts.

Simulated data sets for the parametric bootstrap: for one curve, N data sets of the published design under each account at its best fit
to that curve (`t2_fits.json` in the records), through the explicit forward model (`rivals_sim.py`) (Methods, Rival accounts of the
published curves). The accounts are none, gauss, damped and periodic; `t2_pools_dog.py` adds dog. The paper used N = 1,000.

Inputs: `fig4_rivals/t2_fits.json` (the script that wrote it is not in this repository). Output: `pool_<curve>_<account>.npz` in
OUT_DIR/fig4_rivals/pools.
Command (from the repository root; the curves are heys, gu1 and gu2):
    python analysis/rivals/t2_pools.py <heys|gu1|gu2> 1000 none,gauss,damped,periodic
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
    accounts = sys.argv[3].split(",")
    os.makedirs(C.out_path("pools"), exist_ok=True)
    F = json.load(open(C.rec_path("t2_fits.json")))
    SEED0 = dict(heys=11_000_000, gu1=12_000_000, gu2=13_000_000)[cname]
    for j, account in enumerate(accounts):
        f = F[cname]["fits"][account]
        acc = sim.acc_dict(account, f["par"], f["g"])
        t = time.time()
        R = sim.run_pool(cname, acc, N, SEED0 + 100_000 * (["none", "gauss", "damped", "periodic"].index(account)), workers=4)
        np.savez_compressed(C.out_path(os.path.join("pools", f"pool_{cname}_{account}.npz")), account=account, par=(np.nan if f["par"] is None else f["par"]), g=f["g"], **R)
        print(f"{cname} {account}: {N} data sets at par {f['par']}, g {f['g']} in {time.time() - t:.0f} s; pairs {R['npairs'].mean():.0f}; all-pair mean {np.nanmean(R['base']):.4f}", flush=True)
