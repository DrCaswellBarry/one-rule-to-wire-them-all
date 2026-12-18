"""open_learn_hebb.py: online learning on the open sheet with the covariance rule or with a plain Hebbian rule (--rule).

Serves the control on learning rules (Methods, Learning rule control; the records are in data/records/hebb_norm/). It is
open_learn.py with one added option, --rule {cov, hebb_sub, hebb_div}. With cov it is the covariance rule of the paper and gives the
same result as open_learn.py. hebb_sub is the plain Hebbian rule on r = 1 + u with the summed input weight of each unit held at 0 by
subtracting the mean over its real offsets, and hebb_div the same with the summed input weight held at 1 by division (model/hebb_rules.py).

The sheet runs from noise with adaptation and the directional bias (the code calls it "tilt"); every `every` tau each unit's local
connections (49 x 49 window, radius 1.2 wavelengths) are updated by the chosen rule. The learned connectivity is not fed back onto the
activity (unless --eta is set). Recorded: every `ck` tau the position-specific share q of W over the inner units, the translation
average W_bar over those units, the pattern class and six-fold orientation of the interior, and the velocity of propagation from phase
correlation of interior snapshots 50 tau apart; interior snapshots every 50 tau (float16). For the plain rules it also logs the
largest summed input weight over units against its target.
Inputs: none.
Outputs: open_learn_<tag>.json and .log in OUT_DIR; the learned weights (open_<tag>.pt) and snapshots in OPEN_CACHE.

THE DEFAULTS ARE NOT THE PAPER'S SETTINGS (see open_learn.py). The subtractive control used the confirmatory set's arguments, and its
records are the only ones stored (data/records/hebb_norm/, hebb_sub). Commands that produced them (seeds 21 to 25 each; the other
arguments are those of the L15 runs in RECIPES.md):
    python experiments/open_learn_hebb.py --tag L15hexHS --rule hebb_sub --beta 1.2 --g0 1.1 --m 0.5 --taua 50.0 --tilt 0.1 --angle 13.0 --noise 0.02 --tauw 15000.0 --T 60000.0 --every 4 --dt 0.1 --L 200 --M 60 --seeds 21,22,23,24,25 --shape smooth --geom disc --ck 5000 --snap 50
    python experiments/open_learn_hebb.py --tag L15bandRHS --rule hebb_sub --beta 0.0 [the same other arguments]
The divisive control of the Methods (--rule hebb_div, on a square sheet of 120 units with a 20-unit margin, T 8,000, tau_w 3,000, seed 1) was
run with the covariance rule and both plain rules, for bands (beta 0.0) and a lattice (beta 1.2), as
    python experiments/open_learn_hebb.py --L 120 --M 20 --T 8000 --tauw 3000 --ck 2000 --seed 1 --m 0.5 --tilt 0.1 --angle 13 --beta 1.2 --rule hebb_div --tag Q2_hex_hebb_div
for each of --rule cov, hebb_sub and hebb_div (tags Q2_<band|hex>_<cov|hebb_sub|hebb_div>), each followed by
    python experiments/open_test.py --tag Q2_hex_hebb_div --beta 1.2 --starts 60 --drag 8
The records are in data/records/hebb_norm/quick2/ (learning and test) and quick2_long/ (tests with open_test_long.py).
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import paths  # noqa: E402  (repository paths)
import argparse, json, math, os, time
import numpy as np
import torch
import opensheet as O
import hebb_rules as HR                                  # hebb_sub, hebb_div

CACHE = paths.OPEN_CACHE

p = argparse.ArgumentParser()
p.add_argument("--beta", type=float, default=1.2)
p.add_argument("--g0", type=float, default=1.10)
p.add_argument("--m", type=float, default=2.0)
p.add_argument("--taua", type=float, default=50.0)
p.add_argument("--tilt", type=float, default=0.05)
p.add_argument("--angle", type=float, default=13.0)
p.add_argument("--noise", type=float, default=0.02)
p.add_argument("--tauw", type=float, default=30000.0)
p.add_argument("--T", type=float, default=120000.0)
p.add_argument("--every", type=int, default=4)
p.add_argument("--dt", type=float, default=0.1, help="integration step (tau); 1/dt must be an integer")
p.add_argument("--L", type=int, default=200)
p.add_argument("--M", type=int, default=20)
p.add_argument("--seed", type=int, default=1)
p.add_argument("--seeds", default="", help="comma-separated seeds to run batched; outputs tagged <tag>_s<seed>")
p.add_argument("--angles", default="", help="comma-separated bias angles, one per batch element (with --seeds of equal length or a single seed); outputs tagged <tag>_a<angle>")
p.add_argument("--tilts", default="", help="comma-separated bias magnitudes, one per batch element (with --angles); outputs tagged <tag>_a<angle>_t<tilt>")
p.add_argument("--shape", default="cos", choices=["cos", "smooth"])
p.add_argument("--geom", default="square", choices=["square", "disc"])
p.add_argument("--aniso", type=float, default=0.0, help="stretch of the inhibitory Gaussian along --aniso_angle (opensheet.dog_kernel_aniso)")
p.add_argument("--aniso_angle", type=float, default=0.0, help="axis of the anisotropy, and the preferred wavevector angle of --six")
p.add_argument("--six", type=float, default=0.0, help="six-fold angular modulation of the coupling (opensheet.six_fold), anchoring a hexagonal lattice's orientation")
p.add_argument("--six_r0", type=float, default=0.0, help="if > 0, the six-fold modulation spares short-range connections (weight 1 - exp(-r^2 / 2 r0^2))")
p.add_argument("--jitter", type=float, default=0.0, help="s.d. of the cells' displacement from the square grid (units); 0 = grid")
p.add_argument("--hscale", action="store_true", help="with --jitter: homeostatic scaling of each cell's excitation and inhibition to unit sums")
p.add_argument("--jseed", type=int, default=7)
p.add_argument("--homeo", type=float, default=0.0, help="activity-dependent homeostasis: each unit's threshold integrates its activity's departure from the sheet's\n"
               "                                     mean, tau_h dh/dt = u - s(x) <u>, and enters as - homeo * h (0 = none)")
p.add_argument("--tauh", type=float, default=1000.0, help="time constant of the homeostasis (tau)")
p.add_argument("--eta", type=float, default=0.0, help="feedback: c = (1 - eta) K*u + eta W_hat u, W_hat = W / (W_bar's spectral peak)")
p.add_argument("--eta_on", type=float, default=2000.0, help="feedback starts here (tau) and ramps to eta over the next 2,000 tau")
p.add_argument("--fb_every", type=int, default=10, help="steps between refreshes of the feedback drive W_hat u")
p.add_argument("--dir_Rs", default="", help="direction statistics: comma-separated mean resultant lengths R, one per batch element; the bias's "
               "direction is redrawn from a von Mises distribution about its angle (R 1 = fixed)")
p.add_argument("--dir_everys", default="", help="redraw interval (tau) per batch element, with --dir_Rs")
p.add_argument("--dir_seed", type=int, default=11)
p.add_argument("--init_angles", default="", help="start each batch element from an ideal hexagonal lattice whose first wavevector lies this many degrees "
               "from the bias (as open_rotation_probe.py), instead of from noise; outputs tagged <tag>_i<angle> unless --dir_Rs names them")
p.add_argument("--ck", type=int, default=10000)
p.add_argument("--snap", type=int, default=50)
p.add_argument("--rule", default="cov", choices=["cov", "hebb_sub", "hebb_div"],
               help="cov: the paper's covariance rule (default, identical to open_learn.py); hebb_sub: plain Hebbian on r = 1 + u with each unit's "
                    "summed input weight held at 0 by subtracting the mean over its real offsets; hebb_div: plain Hebbian with the summed input weight "
                    "held at 1 by division (hebb_rules.py)")
p.add_argument("--tag", default="otest")
a = p.parse_args()

seeds = [int(x) for x in a.seeds.split(",")] if a.seeds else [a.seed]
if a.angles:
    angles = [float(x) for x in a.angles.split(",")]
    tilts = [float(x) for x in a.tilts.split(",")] if a.tilts else [a.tilt] * len(angles)
    if len(seeds) == 1:
        seeds = seeds * len(angles)
    assert len(seeds) == len(angles) == len(tilts)
    tags = [f"{a.tag}_a{an:g}" + (f"_t{tl:g}" if a.tilts else "") + (f"_s{sd}" if len(set(seeds)) > 1 else "") for an, tl, sd in zip(angles, tilts, seeds)]
else:
    angles, tilts = None, None
    tags = [f"{a.tag}_s{sd}" for sd in seeds] if a.seeds else [a.tag]
dirR = [float(x) for x in a.dir_Rs.split(",")] if a.dir_Rs else None
if dirR:
    dirE = [float(x) for x in a.dir_everys.split(",")] if a.dir_everys else [500.0] * len(dirR)
    if len(seeds) == 1:
        seeds = seeds * len(dirR)
    assert len(seeds) == len(dirR) == len(dirE) and not angles and a.jitter == 0
    tags = [f"{a.tag}_R{R:g}_e{E:g}" + (f"_s{sd}" if len(set(seeds)) > 1 else "") for R, E, sd in zip(dirR, dirE, seeds)]
    from scipy.special import i0e, i1e
    from scipy.optimize import brentq
    kappas = [None if R >= 1 else (0.0 if R <= 0 else brentq(lambda k: i1e(k) / i0e(k) - R, 1e-9, 1e4)) for R in dirR]
    dir_rng = [np.random.default_rng(a.dir_seed + b) for b in range(len(dirR))]
    dir_now = [a.angle] * len(dirR)
    dir_hist = [[] for _ in dirR]
init_a = [float(x) for x in a.init_angles.split(",")] if a.init_angles else None
if init_a:
    if len(seeds) == 1:
        seeds = seeds * len(init_a)
    assert len(seeds) == len(init_a) and not angles
    if not dirR:
        tags = [f"{a.tag}_i{al:g}" + (f"_s{sd}" if len(set(seeds)) > 1 else "") for al, sd in zip(init_a, seeds)]
B = len(seeds)
torch.manual_seed(seeds[0])
S = O.Sheet(a.L, a.M, tilts if angles else a.tilt, angles if angles else a.angle, shape=a.shape, geom=a.geom, aniso=a.aniso,
            aniso_angle=a.aniso_angle, six=a.six, six_r0=a.six_r0)
N, dev = S.N, O.DEV
if a.jitter > 0:                                         # cells off the grid: the anatomical coupling becomes local, cell by cell
    Wk, _ = O.jittered_coupling(N, a.jitter, a.jseed, tilt=a.tilt, angle=a.angle, six=a.six, six_angle=a.aniso_angle, six_r0=a.six_r0,
                                hscale=a.hscale)
    # the six-fold anchor and the bias are built into Wk, evaluated at each pair's true separation; S.conv is replaced
    S.conv = lambda v: O.apply_local(Wk, v)
Ja = a.m / a.taua
g = a.g0 + Ja
dt = a.dt; per_tau = int(round(1.0 / dt)); assert abs(per_tau * dt - 1.0) < 1e-9
sq = dt ** 0.5
eps = a.every / a.tauw
u = torch.stack([0.1 * torch.randn(N, N, generator=torch.Generator().manual_seed(sd)) for sd in seeds]).to(dev) * S.taper
if init_a:                                               # an ideal hexagonal lattice at a set angle to the bias, plus a little noise
    yy_, xx_ = np.mgrid[0:N, 0:N].astype(np.float64)
    U0 = []
    for al in init_a:
        th = math.radians(a.angle + al)
        U0.append(0.4 * sum(np.cos(2 * np.pi / O.LAM * (xx_ * math.cos(th + j * 2 * math.pi / 3) + yy_ * math.sin(th + j * 2 * math.pi / 3))) for j in range(3)) / 3)
    u = torch.tensor(np.array(U0), dtype=torch.float32, device=dev) * S.taper + 0.2 * u
ad = torch.zeros_like(u)
hth = torch.zeros_like(u)                                # homeostatic threshold (only with --homeo)
full_t = (S.taper > 0.99).to(u.dtype)
n_full = float(full_t.sum())
W = torch.zeros(B, O.KW * O.KW, N, N, device=dev)
mu = torch.zeros(B, N, N, device=dev)
rule = HR.HebbRule(a.rule, N, dev) if a.rule != "cov" else None
snaps, snap_t, lines = [], [], []
ck = [[] for _ in seeds]
t0 = time.time()


def log(x):
    print(x, flush=True)
    lines.append(x)


log(f"[feedback eta {a.eta} from {a.eta_on} tau, ramp 2,000 tau, refreshed every {a.fb_every} steps] " if a.eta > 0 else "")
log(f"open_learn_hebb {a.tag}: rule {a.rule}, {a.geom} sheet, {a.L} interior + {a.shape} edge {a.M} (N {N}; {a.L / O.LAM:.1f} wavelengths), beta {a.beta}, g0 {a.g0} "
    f"(g {g:.4f}), m {a.m}, tau_a {a.taua}, bias {(tilts if angles else a.tilt)} at {(angles if angles else a.angle)} deg, noise {a.noise}, tau_w {a.tauw}, T {a.T}, update every "
    f"{a.every} tau, local window {O.KW} x {O.KW}, seeds {seeds}, directions {('R ' + str(dirR) + ' redrawn every ' + str(dirE) + ' tau') if dirR else 'fixed'}, cell jitter {a.jitter} (seed {a.jseed}; homeostatic scaling {a.hscale}), homeostasis {a.homeo} (tau_h {a.tauh}), anisotropy {a.aniso} and six-fold {a.six} at {a.aniso_angle} deg, device {dev}")
steps = int(round(a.T / dt))
fb = torch.zeros_like(u)
fb_peak = [1.0] * B


def wbar_peak(b):
    wb = W[b][:, S.inner, S.inner].reshape(O.KW * O.KW, -1).mean(1).reshape(O.KW, O.KW).cpu().numpy().astype(np.float64)
    wb = 0.5 * (wb + wb[::-1, ::-1])
    big = np.zeros((512, 512))
    big[:O.KW, :O.KW] = wb
    return float(np.abs(np.fft.fft2(big)).max())


def redraw(s_now):
    t_now, changed = s_now * dt, False
    for b in range(B):
        if kappas[b] is not None and s_now % int(round(dirE[b] / dt)) == 0:
            dev_deg = 0.0 if kappas[b] > 1e3 else float(np.degrees(dir_rng[b].vonmises(0.0, kappas[b])))
            dir_now[b] = a.angle + dev_deg
            dir_hist[b].append([round(t_now, 1), round(dir_now[b], 2)])
            changed = True
    if changed or s_now == 0:
        S.set_tilt(np.full(B, a.tilt), np.array(dir_now))


for s in range(steps):
    if dirR:
        redraw(s)
    c = S.conv(u)
    if a.eta > 0:
        t_now = s * dt
        eta = 0.0 if t_now < a.eta_on else a.eta * min(1.0, (t_now - a.eta_on) / 2000.0)
        if eta > 0:
            if s % (per_tau * 100) == 0:                     # renormalise every 100 tau
                fb_peak = [max(wbar_peak(b), 1e-12) for b in range(B)]
            if s % a.fb_every == 0:
                fb = torch.stack([O.apply_local(W[b], u[b:b + 1])[0] / fb_peak[b] for b in range(B)])
            c = (1.0 - eta) * c + eta * fb
    u = u + dt * (-u + S.taper * torch.tanh(g * c + a.beta * c * c - Ja * ad - a.homeo * hth)) + a.noise * sq * torch.randn_like(u) * S.taper
    if Ja:
        ad = ad + (dt / a.taua) * (u - ad)
    if a.homeo:
        ubar = (u * full_t).sum((-2, -1), keepdim=True) / n_full
        hth = hth + (dt / a.tauh) * (u - S.taper * ubar)
    if (s + 1) % (per_tau * a.every) == 0:
        mu.mul_(1 - eps).add_(u, alpha=eps)
        for b in range(B):
            if rule is None:
                O.local_update(W[b], u[b] - mu[b], eps)
            else:
                rule.update(W[b], u[b], eps)
    if (s + 1) % (per_tau * a.snap) == 0:
        snaps.append(u[:, S.interior, S.interior].to(torch.float16).cpu().numpy())
        snap_t.append(round((s + 1) * dt, 1))
    if (s + 1) % (per_tau * a.ck) == 0:
        for b in range(B):
            q, Wbar = O.q_inner(W[b], S)
            ui = snaps[-1][b].astype(np.float64)
            cls, bal = O.pattern_class(ui)
            th, coh = O.orientation(ui)
            vs = [O.shift(snaps[i - 1][b].astype(np.float64), snaps[i][b].astype(np.float64)) for i in range(max(1, len(snaps) - 20), len(snaps))]
            v = np.mean(np.array(vs), 0) / a.snap
            rec = dict(t=round((s + 1) * dt), q=q, pattern=cls, balance=bal, orientation=round(th, 2), coherence=round(coh, 3),
                       velocity_yx=[round(float(v[0]), 5), round(float(v[1]), 5)], speed=round(float(np.hypot(*v)), 5),
                       direction_deg=round(float(np.degrees(np.arctan2(v[0], v[1]))), 2), sd=round(float(ui.std()), 3),
                       elapsed_min=round((time.time() - t0) / 60, 2))
            if a.homeo:
                hi = hth[b][S.interior, S.interior]
                rec["homeo_rms"] = round(float(hi.std()), 4)
            d = (rec["direction_deg"] - th) % 30.0
            rec["dev_to_line"] = round(min(d, 30.0 - d), 2)
            ck[b].append(rec)
            log(f"  {tags[b]} t {rec['t']:7d} | q {q:.3e} | {cls} {bal} | orientation {th:.1f} (coherence {coh:.2f}) | propagation {rec['direction_deg']} deg "
                f"at {rec['speed']} per tau, {rec['dev_to_line']} deg from the nearest line | sd {rec['sd']}" + (f" | h r.m.s. {rec['homeo_rms']}" if a.homeo else "") + f" | {rec['elapsed_min']} min")

os.makedirs(CACHE, exist_ok=True)
SN = np.stack(snaps, 1)                                  # (B, T, n, n)
for b, (tg, sd) in enumerate(zip(tags, seeds)):
    q, Wbar = O.q_inner(W[b], S)
    args = dict(vars(a), seed=sd, tag=tg)
    if angles:
        args.update(angle=angles[b], tilt=tilts[b])
    if dirR:
        args.update(dir_R=dirR[b], dir_every=dirE[b], dir_kappa=kappas[b], dir_history=dir_hist[b])
    if init_a:
        args.update(init_angle=init_a[b])
    torch.save({"W": W[b].cpu(), "args": args}, os.path.join(CACHE, f"open_{tg}.pt"))
    np.savez_compressed(os.path.join(CACHE, f"open_{tg}_snaps.npz"), snaps=SN[b], t=np.array(snap_t))
    out = dict(args=args, g=g, J_a=Ja, N=N, checkpoints=ck[b], final_q=q, Wbar=Wbar.tolist(), wall_min=round((time.time() - t0) / 60, 2),
               cache=os.path.join(CACHE, f"open_{tg}.pt"), batch=dict(seeds=seeds, tags=tags))
    json.dump(out, open(paths.out(f"open_learn_{tg}.json"), "w"))

if rule is not None:
    for b in range(B):
        rs, wm = rule.rowsum_stats(W[b])
        log(f"  {tags[b]}: max |sum_d W(x, d)| over units {rs:.3e} (max |W| {wm:.3e}); target {0 if a.rule == 'hebb_sub' else 1}")
log(f"final q {q:.3e}; wall {out['wall_min']} min; cached {out['cache']}")
open(paths.out(f"open_learn_{a.tag}.log"), "w").write("\n".join(lines) + "\n")
