"""hebb_rules.py: the two plain Hebbian rules of the normalisation controls, as drop-in replacements for opensheet.local_update.

Methods: Learning rule control. The covariance rule of the paper
is `local_update` in opensheet.py and is not repeated here.

Firing rate r = 1 + u (resting rate 1; r >= 0 because u is in [-1, 1]). There are no neurons outside the N x N array, so r is padded
with zeros there (F.pad, as local_update pads xc). Every update, for all units x and all offsets d of the 49 x 49 window:

    W(x, d) <- (1 - eps) W(x, d) + eps r(x) r(x + d)          (the plain Hebbian step; no means subtracted)

hebb_sub  then subtracts from W(x, .), for every postsynaptic unit x, its mean over the offsets d that fall on real units (inside
          the array), so that sum_d W(x, d) = 0 (its initial value) is held exactly: the total input weight of each neuron is fixed
          (subtractive normalisation, Miller and MacKay 1994). Offsets outside the array carry no neuron: their weight is not part
          of the mean, is never changed and stays 0 (the increment there is 0 because r is padded with 0).
hebb_div  (control) divides W(x, .) by its sum over the window, so that sum_d W(x, d) = 1 and all weights stay positive
          (divisive normalisation). Offsets outside the array again stay 0.

Used by experiments/open_learn_hebb.py. Inputs: the weights W and the activity u of one network. Outputs: none of its own.
It is imported, not run.
"""
import torch
import torch.nn.functional as F
import opensheet as O

R, KW = O.R, O.KW


class HebbRule:
    def __init__(self, rule, N, device):
        assert rule in ("hebb_sub", "hebb_div")
        self.rule, self.N = rule, N
        ones = torch.ones(1, 1, N, N, device=device)
        mask = F.unfold(F.pad(ones, (R, R, R, R)), kernel_size=KW)[0] > 0.5            # (KW*KW, N*N): is x + d on a real unit?
        self.nvalid = mask.sum(0).to(torch.float32)                                       # real offsets per unit (2401 in the bulk)
        self.mask = mask.to(torch.float32) if rule == "hebb_sub" else None               # float, so that the subtraction is one in-place pass

    def update(self, W, u, eps):
        """W (KW*KW, N, N) one network's weights, updated in place; u (N, N) its activity (deviation from rest)."""
        r = 1.0 + u
        P = F.unfold(F.pad(r[None, None], (R, R, R, R)), kernel_size=KW)[0]              # P[d, x] = r(x + d), 0 off the array
        Wf = W.view(KW * KW, -1)
        Wf.mul_(1 - eps).addcmul_(P, r.reshape(1, -1), value=eps)
        if self.rule == "hebb_sub":
            s = Wf.sum(0) / self.nvalid                                                   # off-array entries are 0, so this is the mean over real offsets
            Wf.addcmul_(self.mask, s.unsqueeze(0), value=-1.0)                           # W -= mask * s: subtract on real offsets only (in place, no temporary)
        else:
            tot = Wf.sum(0)
            Wf.div_(torch.where(tot > 0, tot, torch.ones_like(tot)))

    def rowsum_stats(self, W):
        """(max |sum_d W(x, d)| over units, max |W|) as a check of the constraint."""
        s = W.view(KW * KW, -1).sum(0)
        return float(s.abs().max()), float(W.abs().max())
