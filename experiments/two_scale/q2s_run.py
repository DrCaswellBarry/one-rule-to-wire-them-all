"""q2s_run.py: batch runner of the two-length-scale quasipattern test.

Serves Figure S8F to S8L and Methods, Two length scales. The samples are every combination of loop gain, beta, start kind and seed;
they are run in batches (--group gain: one batch per loop gain, with a per-start beta; cond: one batch per (gain, beta), as
open_basin.py; all: one batch). Each batch is saved at once (<out>/grp_<key>.npz: final interiors, optional snapshots, the sample
index) and its window wave counts are appended to <out>/summary.json, so a run can be stopped and resumed (finished batches are
skipped).
Inputs: none (the coupling is built by q2s_kernel.py; no learned weights). Outputs: the files above in --out, and run.log.
Commands that wrote the stored records (data/records/two_scale/res/; --out is a folder of your choice, and the picks files are in
data/records/two_scale/). Run one after another, from the folder that is to hold res/; the bias is the code's "tilt":
  rest test (rest_disc, the coupling at rest: 1,500 tau, no adaptation or bias):
    python experiments/two_scale/q2s_run.py --out res/rest_disc --geom disc --kernel ring --w 0.012 --group gain --gains 1.02,1.05,1.1 --betas 0,0.3,1.2 --starts noise,q1,q2,q12,q12n,q12c,q12cn --seeds 1,2 --T 1500 --snap 100,250,500,1000
    python experiments/two_scale/q2s_timecourse.py res/rest_disc
  propagation recipe (m 0.5, tau_a 50, bias 0.1 at 13 degrees, 3,000 tau) on the conditions picked from the rest test (picks_travel.json):
    python experiments/two_scale/q2s_run.py --out res/travel_disc --geom disc --kernel ring --w 0.012 --group all --pick data/records/two_scale/picks_travel.json --starts noise,q1,q2,q12,q12n,q12c,q12cn --seeds 1,2 --T 3000 --m 0.5 --taua 50 --tilt 0.1 --angle 13 --snap 250,500,750,1000,1250,1500,1750,2000,2250,2500,2750,2900,2950,2975
  persistence check with a perturbation (extended_disc; white-noise kick of s.d. 0.1 at 2,000 tau):
    python experiments/two_scale/q2s_run.py --out res/extended_disc --geom disc --kernel ring --w 0.012 --group all --pick data/records/two_scale/picks_ext.json --starts noise,q1,q2,q12,q12n,q12c,q12cn --seeds 1,2,3,4,5,6 --T 3000 --snap 500,1000,1500,1900,2100,2250,2500 --kick 2000:0.1
  noise starts under the propagation recipe (travel_noise_disc):
    python experiments/two_scale/q2s_run.py --out res/travel_noise_disc --geom disc --kernel ring --w 0.012 --group all --pick data/records/two_scale/picks_travel_noise.json --starts noise --seeds 3,4,5,6 --T 3000 --m 0.5 --taua 50 --tilt 0.1 --angle 13 --snap 250,500,750,1000,1250,1500,1750,2000,2250,2500,2750,2900,2950,2975
  validation against open_basin.py (the paper's coupling, the twelve starts of open_basin.py):
    python experiments/two_scale/q2s_run.py --out res/val_exact_disc --geom disc --kernel dog --basin12 --group cond --gains 1.1 --betas 1.2 --T 1500
The picks files were made from the rest test by a script that is not included; the travel.json summaries in the records were written by an
analysis script that is not included either.
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import paths  # noqa: E402  (repository paths)
import argparse
import json
import os
import time
import numpy as np
import torch
import q2s_lib as L
import q2s_kernel as Q
import q2s_analysis as A
import q2s_triad as T3

p = argparse.ArgumentParser()
p.add_argument("--out", required=True)
p.add_argument("--geom", default="disc", choices=["disc", "square", "disc20", "square60"])
p.add_argument("--kernel", default="ring", choices=["dog", "dogstock", "ring"])
p.add_argument("--w", type=float, default=0.012, help="s.d. in k of the Gaussian bump of ring 1 (cycles per unit)")
p.add_argument("--w2", type=float, default=None, help="same for ring 2 (default: = w)")
p.add_argument("--ratio", type=float, default=1.0, help="height of the ring-2 maximum of the transform relative to ring 1's")
p.add_argument("--R", type=int, default=48, help="half-width of the truncated ring kernel (window 2R + 1)")
p.add_argument("--gains", default="1.02,1.05,1.1")
p.add_argument("--betas", default="0,0.3,1.2")
p.add_argument("--starts", default="noise,q1,q2,q12,q12c")
p.add_argument("--basin12", action="store_true", help="use open_basin.py's twelve starts exactly")
p.add_argument("--seeds", default="1,2")
p.add_argument("--T", type=float, default=1500.0)
p.add_argument("--snap", default="", help="snapshot times, comma-separated, or every:<dt>")
p.add_argument("--m", type=float, default=0.0)
p.add_argument("--taua", type=float, default=50.0)
p.add_argument("--tilt", type=float, default=0.0)
p.add_argument("--angle", type=float, default=13.0)
p.add_argument("--amp", type=float, default=0.4)
p.add_argument("--seed", type=int, default=3, help="torch seed of the noise stream (open_basin.py: 3)")
p.add_argument("--group", default="gain", choices=["gain", "cond", "all"])
p.add_argument("--pick", default="", help="json list of {g, beta, kind, seed}: run only these samples")
p.add_argument("--kick", default="", help="one-off white-noise kicks, t:amp[,t:amp] (added to every sample at time t, times the taper)")
p.add_argument("--noanalyse", action="store_true")
a = p.parse_args()

os.makedirs(a.out, exist_ok=True)
t00 = time.time()
logf = open(os.path.join(a.out, "run.log"), "a")


def log(x):
    print(x, flush=True)
    logf.write(x + "\n")
    logf.flush()


kernel, kinfo = None, None
if a.kernel == "ring":
    kernel, kinfo = Q.ring_kernel(a.w, a.w2 or a.w, a.ratio, R=a.R)
    kdesc = Q.describe(kernel, f"ring w={a.w} w2={a.w2 or a.w} ratio={a.ratio} R={a.R}")
elif a.kernel == "dog":
    from sheet_kernel import dog_kernel_fine
    kernel = dog_kernel_fine()[0]
    kdesc = Q.describe(kernel, "paper DoG (injected)")
else:
    kdesc = dict(label="paper DoG (stock Sheet)")
S = L.make_sheet(a.geom, kernel, a.tilt, a.angle)
N = S.N
log(f"q2s_run {a.out}: geom {a.geom} N {N} interior {S.interior}, kernel {kdesc}, kinfo {kinfo}, device {L.DEV}, torch {torch.__version__}, "
    f"T {a.T}, m {a.m} tau_a {a.taua} bias {a.tilt} at {a.angle}, FS {S.FS}")
json.dump(dict(args=vars(a), kernel=kdesc, kinfo=kinfo, N=N, FS=S.FS, torch=torch.__version__), open(os.path.join(a.out, "meta.json"), "w"), indent=1)
np.save(os.path.join(a.out, "kernel.npy"), kernel if kernel is not None else np.zeros((1, 1)))

seeds = [int(x) for x in a.seeds.split(",")]
st_all = L.basin_starts(N, seeds) if a.basin12 else L.starts(N, a.starts.split(","), seeds, a.amp)
if a.snap.startswith("every:"):
    dt_s = float(a.snap.split(":")[1])
    snap_t = [float(t) for t in np.arange(dt_s, a.T + 1e-9, dt_s)]
else:
    snap_t = [float(x) for x in a.snap.split(",")] if a.snap else []

# the samples: (g, beta, kind, seed, field)
samples = []
if a.pick:
    picks = json.load(open(a.pick))
    for pk in picks:
        f = next(fld for (k_, s_, fld) in st_all if k_ == pk["kind"] and s_ == int(pk["seed"]))
        samples.append((float(pk["g"]), float(pk["beta"]), pk["kind"], int(pk["seed"]), f))
else:
    for g in [float(x) for x in a.gains.split(",")]:
        for b in [float(x) for x in a.betas.split(",")]:
            for (k_, s_, fld) in st_all:
                samples.append((g, b, k_, s_, fld))
groups = {}
for smp in samples:
    key = {"gain": f"g{smp[0]}", "cond": f"g{smp[0]}_b{smp[1]}", "all": "all"}[a.group]
    groups.setdefault(key, []).append(smp)

summ_path = os.path.join(a.out, "summary.json")
summary = json.load(open(summ_path)) if os.path.exists(summ_path) else []

for key, grp in groups.items():
    path = os.path.join(a.out, f"grp_{key}.npz")
    if os.path.exists(path):
        log(f"{key}: exists, skipped")
        continue
    t0 = time.time()
    U0 = np.array([s_[4] for s_ in grp])
    gs, bs = np.array([s_[0] for s_ in grp]), np.array([s_[1] for s_ in grp])
    kicks = [tuple(float(v) for v in k_.split(':')) for k_ in a.kick.split(',')] if a.kick else []
    X, snaps = L.integrate(S, U0, gs, bs, T=a.T, m=a.m, taua=a.taua, seed=a.seed, snap_t=snap_t, log=log if a.T > 1500 or a.group == "all" else None, kicks=kicks)
    Xh = X.astype(np.float16)
    index = [dict(g=s_[0], beta=s_[1], kind=s_[2], seed=s_[3]) for s_ in grp]
    sn = np.stack([snaps[t] for t in snap_t], 1) if snap_t else np.zeros((len(grp), 0, 1, 1), np.float16)
    np.savez_compressed(path, final=Xh, snap=sn, snap_t=np.array(snap_t), index=json.dumps(index))
    line = []
    for b, rec in enumerate(index):
        if a.noanalyse:
            continue
        sm = A.final_summary(Xh[b].astype(np.float64))
        if sm.get("nwin"):
            sm["triad"] = T3.triad_phase(Xh[b].astype(np.float64))
        rec_out = dict(rec, label=A.label(sm), **sm)
        summary.append(rec_out)
        line.append(f"g{rec['g']} b{rec['beta']} {rec['kind']}{rec['seed']}: {rec_out['label']} [ge4 {sm.get('ndom_ge4', '-')}, n1raw mode {sm.get('modal_n1_raw', '-')}]")
    json.dump(summary, open(summ_path, "w"))
    log(f"{key}: {len(grp)} samples, {time.time() - t0:.0f} s\n   " + "\n   ".join(line))
    if L.DEV.type == "mps":
        torch.mps.empty_cache()
log(f"done in {(time.time() - t00) / 60:.1f} min")
