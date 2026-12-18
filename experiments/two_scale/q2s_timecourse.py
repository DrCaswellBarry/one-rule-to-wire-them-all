"""q2s_timecourse.py: window wave counts and global-spectrum peak counts at every stored snapshot time (and the final) for every sample of a run
directory. Writes timecourse.json into OUT_DIR/two_scale/<name of res>/ (the deposited file in the records is not overwritten) (list of dicts: g, beta, kind, seed, t, ge4 (ring-1 paper count, share of windows with 4+ waves), ndom_ge4,
n1_glob, n2_glob, offset2, sd). Prints, per start kind, the mean share over samples against time.
    python q2s_timecourse.py res/rest_disc"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import paths  # noqa: E402  (repository paths)
import sys, json, glob
import numpy as np
import q2s_analysis as A

res = sys.argv[1]
out = []
for f in sorted(glob.glob(f"{res}/grp_*.npz")):
    z = np.load(f, allow_pickle=True)
    idx = json.loads(str(z["index"]))
    st = z["snap_t"]
    T = json.load(open(f"{res}/meta.json"))["args"]["T"]
    for b, r in enumerate(idx):
        series = [(float(t), z["snap"][b, i].astype(np.float64)) for i, t in enumerate(st)] + [(float(T), z["final"][b].astype(np.float64))]
        for t, x in series:
            rec = A.window_counts(x)
            if rec:
                n1r = [min(q["n1_raw"], 4) for q in rec]
                nd = [min(q["ndom"], 4) for q in rec]
                gp = A.global_peaks(x)
                out.append(dict(r, t=t, n1raw_ge4=round(float(np.mean([v >= 4 for v in n1r])), 3), ndom_ge4=round(float(np.mean([v >= 4 for v in nd])), 3),
                                n1raw_mean=round(float(np.mean([q["n1_raw"] for q in rec])), 2), n1_glob=gp["n1_glob"], n2_glob=gp["n2_glob"], offset2=gp["offset2_mean"],
                                psi6_1=gp["psi6_1"], psi12_1=gp["psi12_1"], sd=round(float(x.std()), 3)))
json.dump(out, open(paths.out("two_scale", os.path.basename(os.path.normpath(res)), "timecourse.json"), "w"))
kinds = list(dict.fromkeys(o["kind"] for o in out))
times = sorted({o["t"] for o in out})
print("mean ring-1 (paper-count) share of windows with 4+ waves vs time; mean n1_glob")
for beta in sorted({o["beta"] for o in out}):
    for k in kinds:
        row = []
        for t in times:
            v = [o["n1raw_ge4"] for o in out if o["kind"] == k and o["beta"] == beta and o["t"] == t]
            gl = [o["n1_glob"] for o in out if o["kind"] == k and o["beta"] == beta and o["t"] == t]
            row.append(f"{np.mean(v):.2f}/{np.mean(gl):.1f}" if v else "-")
        print(f"beta {beta:<4} {k:6s} " + "  ".join(f"t{t:.0f}:{r}" for t, r in zip(times, row)))
