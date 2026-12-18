"""Principal components, UMAP, Betti numbers and orientation of the clouds of pushed states (Figures 2B, 2C).

Dimensionality and topology of the clouds of pushed states (Figures 2B and 2C, Figure S2; Methods, Dimensionality and topology).

For each cloud of states (an `.npz` holding the states `X`, and optionally the phases `ph` and times `t`; the pushed clouds of
`experiments/settle_push.py`) the script computes (1) a principal component analysis (variance of the first ten components); (2) a
three-dimensional UMAP embedding of the first six components (cosine metric, as in Gardner et al., 2022); (3) Betti numbers with
shuffle thresholds (`topology_robust.betti_robust`; m points by greedy subsampling, S shuffles of the principal coordinates); (4) each
state's lattice orientation (angle of the strongest wavevector on the critical ring, mod 60 degrees for lattices, mod 180 degrees for
bands) and the share of its power in its strongest one or three waves, so that the sheet's own coupling (orientation free) can be
compared with the learned connectivity (orientation fixed).

It needs umap-learn, so run it in the second environment (`requirements-umap.txt`). Environment variables TOPO_M (default 400) and
TOPO_SHUFFLES (default 10) set m and S.
Outputs (OUT_DIR/fig2push): `fig2an_<name>.npz` (principal components, embedding, orientation, wave shares) and `fig2an_<name>.json`.
Command (from the repository root):
    <second environment>/bin/python analysis/fig2_analysis.py <cloud.npz> [<cloud.npz> ...]
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import paths  # noqa: E402  (repository paths)
import sys, os, json, time
import numpy as np
from sklearn.decomposition import PCA
import umap
from topology_robust import betti_robust

OUT = os.path.join(paths.OUT_DIR, "fig2push"); os.makedirs(OUT, exist_ok=True)
M = int(os.environ.get("TOPO_M", "400")); SH = int(os.environ.get("TOPO_SHUFFLES", "10"))
LAM0 = 19.6                       # wavelength in units at full resolution; drift files hold every second unit (70 x 70, lambda 9.8 px)
_RING = {}


def ring_for(n):
    """Hann window, ring mask and ring angles for an n x n state (lambda scaled with n: 140 full resolution, 70 half)."""
    if n not in _RING:
        lam = LAM0 * n / 140.0
        w = np.outer(np.hanning(n), np.hanning(n))
        f4 = np.fft.fftfreq(4 * n); KY, KX = np.meshgrid(f4, f4, indexing="ij")
        ring = (np.abs(np.hypot(KY, KX) - 1 / lam) < 0.3 / lam) & ((KY > 0) | ((KY == 0) & (KX > 0)))
        idx = np.where(ring.ravel())[0]
        _RING[n] = (w, idx, np.degrees(np.arctan2(KY.ravel()[idx], KX.ravel()[idx])) % 180.0)
    return _RING[n]


def orient(x):
    n = x.shape[0]; w, IDX, ANG = ring_for(n)
    P = (np.abs(np.fft.fft2((x - x.mean()) * w, s=(4 * n, 4 * n))) ** 2).ravel()[IDX]
    tot = P.sum() + 1e-12
    order = np.argsort(-P); peaks = []
    for i in order:
        if all(min(abs(ANG[i] - b), 180 - abs(ANG[i] - b)) >= 20 for b, _ in peaks):
            peaks.append((ANG[i], P[i]))
        if len(peaks) >= 3: break
    a1 = peaks[0][0]
    # share of ring power within +-6 deg of the strongest direction, and of the three strongest directions
    def near(a): return np.minimum(np.abs(ANG - a), 180 - np.abs(ANG - a)) <= 6
    s1 = P[near(a1)].sum() / tot
    s3 = sum(P[near(a)].sum() for a, _ in peaks) / tot
    return a1, s1, s3


for path in sys.argv[1:]:
    t0 = time.time()
    name = os.path.basename(path).replace("settle_many_", "").replace(".npz", "")
    # every saved state of every start; t (time of each state) is kept for colouring
    z = np.load(path); X = z["X"].astype(np.float32)
    ori = np.array([orient(x.astype(np.float64)) for x in X])
    F = X.reshape(len(X), -1); F -= F.mean(0, keepdims=True)
    pca = PCA(n_components=10, svd_solver="randomized", random_state=0); P = pca.fit_transform(F)
    emb = umap.UMAP(n_components=3, n_neighbors=50, min_dist=0.6, metric="cosine", random_state=0).fit_transform(P[:, :6])
    betti, info = betti_robust(F, m=M, shuffles=SH)
    rec = dict(name=name, n=len(X), var_ratio=np.round(pca.explained_variance_ratio_, 4).tolist(), betti=betti, topo=info,
               orientation_deg_quantiles=np.percentile(ori[:, 0], [5, 25, 50, 75, 95]).round(2).tolist(),
               share1_median=float(np.median(ori[:, 1])), share3_median=float(np.median(ori[:, 2])),
               minutes=round((time.time() - t0) / 60, 1))
    print(json.dumps(rec), flush=True)
    np.savez_compressed(os.path.join(OUT, f"fig2an_{name}.npz"), pcs=P.astype(np.float32), umap=emb.astype(np.float32),
                        ori=ori.astype(np.float32), ph=z["ph"] if "ph" in z.files else np.zeros(0),
                        t=z["t"] if "t" in z.files else np.zeros(0))
    json.dump(rec, open(os.path.join(OUT, f"fig2an_{name}.json"), "w"), indent=1)
