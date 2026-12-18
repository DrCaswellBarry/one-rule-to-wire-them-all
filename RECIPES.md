# Commands

The command that produced each saved record or figure of the paper, with its arguments, taken from the `args` stored in the record or from
the docstring of the script. Run each from the repository root; the scripts write to `out/` (`OUT_DIR`) and read the saved records in
`data/records/` (`paths.py`). Files in `out/` are read in preference to the deposited records of the same name, so empty `out/` before a
run that is to use the deposited records. Learning runs write the learned weights to `OPEN_CACHE` (default `cache/`; about 1 GB for each
network), which the tests then read. A few commands could not be recovered; the exceptions are listed at the end of this file.

The learning, test, drive and placement commands in section 1 are rebuilt from the `args` stored in the saved records, so each is the
command that the record shows, not the script's default. A flag is omitted when the stored value is empty or false. Nothing in this
folder starts a full-size run: each learning command takes about 40 minutes to 5 hours for a batch of five seeds on a graphics processor (median 111 minutes over the 18 batches in the records, which ran on different machines).

Defaults that are not the paper's settings (taken from the code):

| script | default | paper |
|---|---|---|
| `open_learn.py` | adaptation m 2, bias 0.05, square sheet, tau_w 30,000, T 120,000 | m 0.5, bias 0.1, smooth-edged disc (`--geom disc --shape smooth --L 200 --M 60`), tau_w 15,000, T 60,000 (confirmatory set) |
| `settle_push.py` | push `--delta 0.8` | 0.4 |
| `drive_pushmap_batch.py` | `--T 16000` | 20,000 |
| `open_map_gpu.py` | square sheet with a 20-unit taper | environment `SHEET_GEOM=disc SHEET_SHAPE=smooth SHEET_M=60` (the pattern map and `open_map_gpu.py ramp`) |
| `ramp_panel.py`, `ramp_rates.py`, `ramp_snaps.py` | disc with a raised-cosine margin of 20 (margin fixed in the code; `SHEET_M` and `OUT_SUFFIX` are ignored) | the same: disc, raised cosine, margin 20 (Figure 3C) |

## 1. Learning runs, tests and placement (from the stored arguments)

### Learning runs (experiments/open_learn.py), one command per batch

Each command is rebuilt from the `args` stored in the run records and is one command for the whole batch. `--tag` is the bare tag. The script adds the suffix itself (`_s<seed>` with `--seeds`; `_i<angle>` with `--init_angles`; `_a<angle>` and `_t<tilt>` with `--angles` and `--tilts`; `_R<R>_e<every>` with `--dir_Rs`), so the records listed beneath each command are the ones it writes. Every list was checked by applying the script's own tag rule to the stored arguments. The directory of a record in `data/records/` is given in MANIFEST.md.

```
python experiments/open_learn.py --tag JIT2band_j0.1_hsh --beta 0.0 --g0 1.1 --m 0.5 --taua 50.0 --tilt 0.1 --angle 13.0 --noise 0.02 --tauw 15000.0 --T 30000.0 --every 4 --dt 0.1 --L 200 --M 60 --seeds 41,42,43 --shape smooth --geom disc --aniso 0.0 --aniso_angle 0.0 --six 0.0 --six_r0 0.0 --jitter 0.1 --hscale --jseed 7 --homeo 1.0 --tauh 1000.0 --eta 0.0 --eta_on 2000.0 --fb_every 10 --dir_seed 11 --ck 5000 --snap 50
```
Records: JIT2band_j0.1_hsh_s41, JIT2band_j0.1_hsh_s42, JIT2band_j0.1_hsh_s43

```
python experiments/open_learn.py --tag JIT2band_j0.2_hsh --beta 0.0 --g0 1.1 --m 0.5 --taua 50.0 --tilt 0.1 --angle 13.0 --noise 0.02 --tauw 15000.0 --T 30000.0 --every 4 --dt 0.1 --L 200 --M 60 --seeds 41,42,43 --shape smooth --geom disc --aniso 0.0 --aniso_angle 0.0 --six 0.0 --six_r0 0.0 --jitter 0.2 --hscale --jseed 7 --homeo 1.0 --tauh 1000.0 --eta 0.0 --eta_on 2000.0 --fb_every 10 --dir_seed 11 --ck 5000 --snap 50
```
Records: JIT2band_j0.2_hsh_s41, JIT2band_j0.2_hsh_s42, JIT2band_j0.2_hsh_s43

```
python experiments/open_learn.py --tag JIT2hex_j0.1_hsh --beta 1.2 --g0 1.1 --m 0.5 --taua 50.0 --tilt 0.1 --angle 13.0 --noise 0.02 --tauw 15000.0 --T 30000.0 --every 4 --dt 0.1 --L 200 --M 60 --seeds 41,42,43 --shape smooth --geom disc --aniso 0.0 --aniso_angle 0.0 --six 0.0 --six_r0 0.0 --jitter 0.1 --hscale --jseed 7 --homeo 1.0 --tauh 1000.0 --eta 0.0 --eta_on 2000.0 --fb_every 10 --dir_seed 11 --init_angles 15,15,15 --ck 5000 --snap 50
```
Records: JIT2hex_j0.1_hsh_i15_s41, JIT2hex_j0.1_hsh_i15_s42, JIT2hex_j0.1_hsh_i15_s43

```
python experiments/open_learn.py --tag JIT2hex_j0.2_hsh --beta 1.2 --g0 1.1 --m 0.5 --taua 50.0 --tilt 0.1 --angle 13.0 --noise 0.02 --tauw 15000.0 --T 30000.0 --every 4 --dt 0.1 --L 200 --M 60 --seeds 41,42,43 --shape smooth --geom disc --aniso 0.0 --aniso_angle 0.0 --six 0.0 --six_r0 0.0 --jitter 0.2 --hscale --jseed 7 --homeo 1.0 --tauh 1000.0 --eta 0.0 --eta_on 2000.0 --fb_every 10 --dir_seed 11 --init_angles 15,15,15 --ck 5000 --snap 50
```
Records: JIT2hex_j0.2_hsh_i15_s41, JIT2hex_j0.2_hsh_i15_s42, JIT2hex_j0.2_hsh_i15_s43

```
python experiments/open_learn.py --tag JIT2hex_j0 --beta 1.2 --g0 1.1 --m 0.5 --taua 50.0 --tilt 0.1 --angle 13.0 --noise 0.02 --tauw 15000.0 --T 30000.0 --every 4 --dt 0.1 --L 200 --M 60 --seeds 41,42,43 --shape smooth --geom disc --aniso 0.0 --aniso_angle 0.0 --six 0.0 --six_r0 0.0 --jitter 0.0 --jseed 7 --homeo 0.0 --tauh 1000.0 --eta 0.0 --eta_on 2000.0 --fb_every 10 --dir_seed 11 --init_angles 15,15,15 --ck 5000 --snap 50
```
Records: JIT2hex_j0_i15_s41, JIT2hex_j0_i15_s42, JIT2hex_j0_i15_s43

```
python experiments/open_learn.py --tag L15bandR --beta 0.0 --g0 1.1 --m 0.5 --taua 50.0 --tilt 0.1 --angle 13.0 --noise 0.02 --tauw 15000.0 --T 60000.0 --every 4 --dt 0.1 --L 200 --M 60 --seeds 21,22,23,24,25 --shape smooth --geom disc --aniso 0.0 --aniso_angle 0.0 --six 0.0 --six_r0 0.0 --jitter 0.0 --jseed 7 --homeo 0.0 --tauh 1000.0 --eta 0.0 --eta_on 2000.0 --fb_every 10 --dir_seed 11 --ck 5000 --snap 50
```
Records: L15bandR_s21, L15bandR_s22, L15bandR_s23, L15bandR_s24, L15bandR_s25

```
python experiments/open_learn.py --tag L15bandR --beta 0.0 --g0 1.1 --m 0.5 --taua 50.0 --tilt 0.1 --angle 13.0 --noise 0.02 --tauw 15000.0 --T 60000.0 --every 4 --dt 0.1 --L 200 --M 60 --seeds 26,27,28,29,30 --shape smooth --geom disc --aniso 0.0 --aniso_angle 0.0 --six 0.0 --six_r0 0.0 --jitter 0.0 --jseed 7 --homeo 0.0 --tauh 1000.0 --eta 0.0 --eta_on 2000.0 --fb_every 10 --dir_seed 11 --ck 5000 --snap 50
```
Records: L15bandR_s26, L15bandR_s27, L15bandR_s28, L15bandR_s29, L15bandR_s30

```
python experiments/open_learn.py --tag L15bandR --beta 0.0 --g0 1.1 --m 0.5 --taua 50.0 --tilt 0.1 --angle 13.0 --noise 0.02 --tauw 15000.0 --T 60000.0 --every 4 --dt 0.1 --L 200 --M 60 --seeds 31,32,33,34,35 --shape smooth --geom disc --aniso 0.0 --aniso_angle 0.0 --six 0.0 --six_r0 0.0 --jitter 0.0 --jseed 7 --homeo 0.0 --tauh 1000.0 --eta 0.0 --eta_on 2000.0 --fb_every 10 --dir_seed 11 --ck 5000 --snap 50
```
Records: L15bandR_s31, L15bandR_s32, L15bandR_s33, L15bandR_s34, L15bandR_s35

```
python experiments/open_learn.py --tag L15bandR --beta 0.0 --g0 1.1 --m 0.5 --taua 50.0 --tilt 0.1 --angle 13.0 --noise 0.02 --tauw 15000.0 --T 60000.0 --every 4 --dt 0.1 --L 200 --M 60 --seeds 36,37,38,39,40 --shape smooth --geom disc --aniso 0.0 --aniso_angle 0.0 --six 0.0 --six_r0 0.0 --jitter 0.0 --jseed 7 --homeo 0.0 --tauh 1000.0 --eta 0.0 --eta_on 2000.0 --fb_every 10 --dir_seed 11 --ck 5000 --snap 50
```
Records: L15bandR_s36, L15bandR_s37, L15bandR_s38, L15bandR_s39, L15bandR_s40

```
python experiments/open_learn.py --tag L15band --beta 0.0 --g0 1.1 --m 0.5 --taua 50.0 --tilt 0.1 --angle 13.0 --noise 0.02 --tauw 15000.0 --T 60000.0 --every 4 --dt 0.1 --L 200 --M 60 --seeds 21,22,23,24,25 --shape smooth --geom disc --aniso 0.0 --aniso_angle 0.0 --six 0.0 --six_r0 0.0 --jitter 0.0 --jseed 7 --homeo 0.0 --tauh 1000.0 --eta 0.0 --eta_on 2000.0 --fb_every 10 --dir_seed 11 --ck 5000 --snap 50
```
Records: L15band_s21, L15band_s22, L15band_s23, L15band_s24, L15band_s25

```
python experiments/open_learn.py --tag L15band --beta 0.0 --g0 1.1 --m 0.5 --taua 50.0 --tilt 0.1 --angle 13.0 --noise 0.02 --tauw 15000.0 --T 60000.0 --every 4 --dt 0.1 --L 200 --M 60 --seeds 26,27,28,29,30 --shape smooth --geom disc --aniso 0.0 --aniso_angle 0.0 --six 0.0 --six_r0 0.0 --jitter 0.0 --jseed 7 --homeo 0.0 --tauh 1000.0 --eta 0.0 --eta_on 2000.0 --fb_every 10 --dir_seed 11 --ck 5000 --snap 50
```
Records: L15band_s26, L15band_s27, L15band_s28, L15band_s29, L15band_s30

```
python experiments/open_learn.py --tag L15band --beta 0.0 --g0 1.1 --m 0.5 --taua 50.0 --tilt 0.1 --angle 13.0 --noise 0.02 --tauw 15000.0 --T 60000.0 --every 4 --dt 0.1 --L 200 --M 60 --seeds 31,32,33,34,35 --shape smooth --geom disc --aniso 0.0 --aniso_angle 0.0 --six 0.0 --six_r0 0.0 --jitter 0.0 --jseed 7 --homeo 0.0 --tauh 1000.0 --eta 0.0 --eta_on 2000.0 --fb_every 10 --dir_seed 11 --ck 5000 --snap 50
```
Records: L15band_s31, L15band_s32, L15band_s33, L15band_s34, L15band_s35

```
python experiments/open_learn.py --tag L15band --beta 0.0 --g0 1.1 --m 0.5 --taua 50.0 --tilt 0.1 --angle 13.0 --noise 0.02 --tauw 15000.0 --T 60000.0 --every 4 --dt 0.1 --L 200 --M 60 --seeds 36,37,38,39,40 --shape smooth --geom disc --aniso 0.0 --aniso_angle 0.0 --six 0.0 --six_r0 0.0 --jitter 0.0 --jseed 7 --homeo 0.0 --tauh 1000.0 --eta 0.0 --eta_on 2000.0 --fb_every 10 --dir_seed 11 --ck 5000 --snap 50
```
Records: L15band_s36, L15band_s37, L15band_s38, L15band_s39, L15band_s40

```
python experiments/open_learn.py --tag L15dt05 --beta 1.2 --g0 1.1 --m 0.5 --taua 50.0 --tilt 0.1 --angle 13.0 --noise 0.02 --tauw 15000.0 --T 60000.0 --every 4 --dt 0.05 --L 200 --M 60 --seeds 21 --shape smooth --geom disc --aniso 0.0 --aniso_angle 0.0 --six 0.0 --six_r0 0.0 --jitter 0.0 --jseed 7 --homeo 0.0 --tauh 1000.0 --eta 0.0 --eta_on 2000.0 --fb_every 10 --dir_seed 11 --ck 5000 --snap 50
```
Records: L15dt05_s21

```
python experiments/open_learn.py --tag L15dt10 --beta 1.2 --g0 1.1 --m 0.5 --taua 50.0 --tilt 0.1 --angle 13.0 --noise 0.02 --tauw 15000.0 --T 60000.0 --every 4 --dt 0.1 --L 200 --M 60 --seeds 21 --shape smooth --geom disc --aniso 0.0 --aniso_angle 0.0 --six 0.0 --six_r0 0.0 --jitter 0.0 --jseed 7 --homeo 0.0 --tauh 1000.0 --eta 0.0 --eta_on 2000.0 --fb_every 10 --dir_seed 11 --ck 5000 --snap 50
```
Records: L15dt10_s21

```
python experiments/open_learn.py --tag L15hex --beta 1.2 --g0 1.1 --m 0.5 --taua 50.0 --tilt 0.1 --angle 13.0 --noise 0.02 --tauw 15000.0 --T 60000.0 --every 4 --dt 0.1 --L 200 --M 60 --seeds 21,22,23,24,25 --shape smooth --geom disc --aniso 0.0 --aniso_angle 0.0 --six 0.0 --six_r0 0.0 --jitter 0.0 --jseed 7 --homeo 0.0 --tauh 1000.0 --eta 0.0 --eta_on 2000.0 --fb_every 10 --dir_seed 11 --ck 5000 --snap 50
```
Records: L15hex_s21, L15hex_s22, L15hex_s23, L15hex_s24, L15hex_s25

```
python experiments/open_learn.py --tag L15hex --beta 1.2 --g0 1.1 --m 0.5 --taua 50.0 --tilt 0.1 --angle 13.0 --noise 0.02 --tauw 15000.0 --T 60000.0 --every 4 --dt 0.1 --L 200 --M 60 --seeds 26,27,28,29,30 --shape smooth --geom disc --aniso 0.0 --aniso_angle 0.0 --six 0.0 --six_r0 0.0 --jitter 0.0 --jseed 7 --homeo 0.0 --tauh 1000.0 --eta 0.0 --eta_on 2000.0 --fb_every 10 --dir_seed 11 --ck 5000 --snap 50
```
Records: L15hex_s26, L15hex_s27, L15hex_s28, L15hex_s29, L15hex_s30

```
python experiments/open_learn.py --tag L15hex --beta 1.2 --g0 1.1 --m 0.5 --taua 50.0 --tilt 0.1 --angle 13.0 --noise 0.02 --tauw 15000.0 --T 60000.0 --every 4 --dt 0.1 --L 200 --M 60 --seeds 31,32,33,34,35 --shape smooth --geom disc --aniso 0.0 --aniso_angle 0.0 --six 0.0 --six_r0 0.0 --jitter 0.0 --jseed 7 --homeo 0.0 --tauh 1000.0 --eta 0.0 --eta_on 2000.0 --fb_every 10 --dir_seed 11 --ck 5000 --snap 50
```
Records: L15hex_s31, L15hex_s32, L15hex_s33, L15hex_s34, L15hex_s35

```
python experiments/open_learn.py --tag L15hex --beta 1.2 --g0 1.1 --m 0.5 --taua 50.0 --tilt 0.1 --angle 13.0 --noise 0.02 --tauw 15000.0 --T 60000.0 --every 4 --dt 0.1 --L 200 --M 60 --seeds 36,37,38,39,40 --shape smooth --geom disc --aniso 0.0 --aniso_angle 0.0 --six 0.0 --six_r0 0.0 --jitter 0.0 --jseed 7 --homeo 0.0 --tauh 1000.0 --eta 0.0 --eta_on 2000.0 --fb_every 10 --dir_seed 11 --ck 5000 --snap 50
```
Records: L15hex_s36, L15hex_s37, L15hex_s38, L15hex_s39, L15hex_s40

```
python experiments/open_learn.py --tag L15hex --beta 1.2 --g0 1.1 --m 0.5 --taua 50.0 --tilt 0.1 --angle 13.0 --noise 0.02 --tauw 15000.0 --T 60000.0 --every 4 --dt 0.1 --L 200 --M 60 --seeds 41,42,43,44,45 --shape smooth --geom disc --aniso 0.0 --aniso_angle 0.0 --six 0.0 --six_r0 0.0 --jitter 0.0 --jseed 7 --homeo 0.0 --tauh 1000.0 --eta 0.0 --eta_on 2000.0 --fb_every 10 --dir_seed 11 --ck 5000 --snap 50
```
Records: L15hex_s41, L15hex_s42, L15hex_s43, L15hex_s44, L15hex_s45

```
python experiments/open_learn.py --tag L15hex --beta 1.2 --g0 1.1 --m 0.5 --taua 50.0 --tilt 0.1 --angle 13.0 --noise 0.02 --tauw 15000.0 --T 60000.0 --every 4 --dt 0.1 --L 200 --M 60 --seeds 46,47,48,49,50 --shape smooth --geom disc --aniso 0.0 --aniso_angle 0.0 --six 0.0 --six_r0 0.0 --jitter 0.0 --jseed 7 --homeo 0.0 --tauh 1000.0 --eta 0.0 --eta_on 2000.0 --fb_every 10 --dir_seed 11 --ck 5000 --snap 50
```
Records: L15hex_s46, L15hex_s47, L15hex_s48, L15hex_s49, L15hex_s50

```
python experiments/open_learn.py --tag L15hex --beta 1.2 --g0 1.1 --m 0.5 --taua 50.0 --tilt 0.1 --angle 13.0 --noise 0.02 --tauw 15000.0 --T 60000.0 --every 4 --dt 0.1 --L 200 --M 60 --seeds 51,52,53,54,55 --shape smooth --geom disc --aniso 0.0 --aniso_angle 0.0 --six 0.0 --six_r0 0.0 --jitter 0.0 --jseed 7 --homeo 0.0 --tauh 1000.0 --eta 0.0 --eta_on 2000.0 --fb_every 10 --dir_seed 11 --ck 5000 --snap 50
```
Records: L15hex_s51, L15hex_s52, L15hex_s53, L15hex_s54, L15hex_s55

```
python experiments/open_learn.py --tag L15hex --beta 1.2 --g0 1.1 --m 0.5 --taua 50.0 --tilt 0.1 --angle 13.0 --noise 0.02 --tauw 15000.0 --T 60000.0 --every 4 --dt 0.1 --L 200 --M 60 --seeds 56,57,58,59,60 --shape smooth --geom disc --aniso 0.0 --aniso_angle 0.0 --six 0.0 --six_r0 0.0 --jitter 0.0 --jseed 7 --homeo 0.0 --tauh 1000.0 --eta 0.0 --eta_on 2000.0 --fb_every 10 --dir_seed 11 --ck 5000 --snap 50
```
Records: L15hex_s56, L15hex_s57, L15hex_s58, L15hex_s59, L15hex_s60

```
python experiments/open_learn.py --tag L15hexb0.3 --beta 0.3 --g0 1.1 --m 0.5 --taua 50.0 --tilt 0.1 --angle 13.0 --noise 0.02 --tauw 15000.0 --T 60000.0 --every 4 --dt 0.1 --L 200 --M 60 --seeds 21,22,23 --shape smooth --geom disc --aniso 0.0 --aniso_angle 0.0 --six 0.0 --six_r0 0.0 --jitter 0.0 --jseed 7 --homeo 0.0 --tauh 1000.0 --eta 0.0 --eta_on 2000.0 --fb_every 10 --dir_seed 11 --ck 5000 --snap 50
```
Records: L15hexb0.3_s21, L15hexb0.3_s22, L15hexb0.3_s23

```
python experiments/open_learn.py --tag L15hexb0.6 --beta 0.6 --g0 1.1 --m 0.5 --taua 50.0 --tilt 0.1 --angle 13.0 --noise 0.02 --tauw 15000.0 --T 60000.0 --every 4 --dt 0.1 --L 200 --M 60 --seeds 21,22,23 --shape smooth --geom disc --aniso 0.0 --aniso_angle 0.0 --six 0.0 --six_r0 0.0 --jitter 0.0 --jseed 7 --homeo 0.0 --tauh 1000.0 --eta 0.0 --eta_on 2000.0 --fb_every 10 --dir_seed 11 --ck 5000 --snap 50
```
Records: L15hexb0.6_s21, L15hexb0.6_s22, L15hexb0.6_s23

```
python experiments/open_learn.py --tag L15hexfb --beta 1.2 --g0 1.1 --m 0.5 --taua 50.0 --tilt 0.1 --angle 13.0 --noise 0.02 --tauw 15000.0 --T 60000.0 --every 4 --dt 0.1 --L 200 --M 60 --seeds 21,22,23 --shape smooth --geom disc --aniso 0.0 --aniso_angle 0.0 --six 0.0 --six_r0 0.0 --jitter 0.0 --jseed 7 --homeo 0.0 --tauh 1000.0 --eta 0.1 --eta_on 2000.0 --fb_every 10 --dir_seed 11 --ck 5000 --snap 50
```
Records: L15hexfb_s21, L15hexfb_s22, L15hexfb_s23

```
python experiments/open_learn.py --tag L30hex --beta 1.2 --g0 1.1 --m 0.5 --taua 50.0 --tilt 0.1 --angle 13.0 --noise 0.02 --tauw 30000.0 --T 120000.0 --every 4 --dt 0.1 --L 200 --M 60 --seeds 25,29,30,31,36,38 --shape smooth --geom disc --aniso 0.0 --aniso_angle 0.0 --six 0.0 --six_r0 0.0 --jitter 0.0 --jseed 7 --homeo 0.0 --tauh 1000.0 --eta 0.0 --eta_on 2000.0 --fb_every 10 --dir_seed 11 --ck 5000 --snap 50
```
Records: L30hex_s25, L30hex_s29, L30hex_s30, L30hex_s31, L30hex_s36, L30hex_s38

```
python experiments/open_learn.py --tag L60band --beta 0.0 --g0 1.1 --m 0.5 --taua 50.0 --tilt 0.1 --angle 13.0 --noise 0.02 --tauw 60000.0 --T 120000.0 --every 4 --dt 0.1 --L 200 --M 60 --seeds 30,37,33,36,39 --shape smooth --geom disc --aniso 0.0 --aniso_angle 0.0 --six 0.0 --six_r0 0.0 --jitter 0.0 --jseed 7 --homeo 0.0 --tauh 1000.0 --eta 0.0 --eta_on 2000.0 --fb_every 10 --dir_seed 11 --ck 5000 --snap 50
```
Records: L60band_s30, L60band_s37, L60band_s33, L60band_s36, L60band_s39

```
python experiments/open_learn.py --tag L60hex --beta 1.2 --g0 1.1 --m 0.5 --taua 50.0 --tilt 0.1 --angle 13.0 --noise 0.02 --tauw 60000.0 --T 120000.0 --every 4 --dt 0.1 --L 200 --M 60 --seeds 25,29,30,31,36,38 --shape smooth --geom disc --aniso 0.0 --aniso_angle 0.0 --six 0.0 --six_r0 0.0 --jitter 0.0 --jseed 7 --homeo 0.0 --tauh 1000.0 --eta 0.0 --eta_on 2000.0 --fb_every 10 --dir_seed 11 --ck 5000 --snap 50
```
Records: L60hex_s25, L60hex_s29, L60hex_s30, L60hex_s31, L60hex_s36, L60hex_s38

```
python experiments/open_learn.py --tag NAhex --beta 1.2 --g0 1.1 --m 0.5 --taua 50.0 --tilt 0.1 --angle 13.0 --noise 0.02 --tauw 15000.0 --T 60000.0 --every 4 --dt 0.1 --L 200 --M 60 --seeds 1 --shape smooth --geom disc --aniso 0.0 --aniso_angle 0.0 --six 0.0 --six_r0 0.0 --jitter 0.0 --jseed 7 --homeo 0.0 --tauh 1000.0 --eta 0.0 --eta_on 2000.0 --fb_every 10 --dir_seed 11 --init_angles 2,15,26,27.5,29 --ck 5000 --snap 50
```
Records: NAhex_i2, NAhex_i15, NAhex_i26, NAhex_i27.5, NAhex_i29

```
python experiments/open_learn.py --tag b15band --beta 0.0 --g0 1.1 --m 0.5 --taua 50.0 --tilt 0.15 --angle 13.0 --noise 0.02 --tauw 10000.0 --T 30000.0 --every 4 --dt 0.1 --L 200 --M 60 --seeds 1,2,8,12,13 --shape smooth --geom disc --aniso 0.0 --aniso_angle 0.0 --six 0.0 --six_r0 0.0 --jitter 0.0 --jseed 7 --homeo 0.0 --tauh 1000.0 --eta 0.0 --eta_on 2000.0 --fb_every 10 --dir_seed 11 --ck 5000 --snap 50
```
Records: b15band_s1, b15band_s2, b15band_s8, b15band_s12, b15band_s13

```
python experiments/open_learn.py --tag b15hex --beta 1.2 --g0 1.1 --m 0.5 --taua 50.0 --tilt 0.15 --angle 13.0 --noise 0.02 --tauw 10000.0 --T 30000.0 --every 4 --dt 0.1 --L 200 --M 60 --seed 1 --shape smooth --geom disc --aniso 0.0 --aniso_angle 0.0 --six 0.0 --six_r0 0.0 --jitter 0.0 --jseed 7 --homeo 0.0 --tauh 1000.0 --eta 0.0 --eta_on 2000.0 --fb_every 10 --dir_seed 11 --init_angles 2,4,20,22.5,25,28 --ck 5000 --snap 50
```
Records: b15hex_i2, b15hex_i4, b15hex_i20, b15hex_i22.5, b15hex_i25, b15hex_i28

```
python experiments/open_learn.py --tag b2band --beta 0.0 --g0 1.1 --m 0.5 --taua 50.0 --tilt 0.2 --angle 13.0 --noise 0.02 --tauw 10000.0 --T 30000.0 --every 4 --dt 0.1 --L 200 --M 60 --seeds 1,2,8,12,13 --shape smooth --geom disc --aniso 0.0 --aniso_angle 0.0 --six 0.0 --six_r0 0.0 --jitter 0.0 --jseed 7 --homeo 0.0 --tauh 1000.0 --eta 0.0 --eta_on 2000.0 --fb_every 10 --dir_seed 11 --ck 5000 --snap 50
```
Records: b2band_s1, b2band_s2, b2band_s8, b2band_s12, b2band_s13

```
python experiments/open_learn.py --tag b2hex --beta 1.2 --g0 1.1 --m 0.5 --taua 50.0 --tilt 0.2 --angle 13.0 --noise 0.02 --tauw 10000.0 --T 30000.0 --every 4 --dt 0.1 --L 200 --M 60 --seed 1 --shape smooth --geom disc --aniso 0.0 --aniso_angle 0.0 --six 0.0 --six_r0 0.0 --jitter 0.0 --jseed 7 --homeo 0.0 --tauh 1000.0 --eta 0.0 --eta_on 2000.0 --fb_every 10 --dir_seed 11 --init_angles 2,4,20,22.5,25,28 --ck 5000 --snap 50
```
Records: b2hex_i2, b2hex_i4, b2hex_i20, b2hex_i22.5, b2hex_i25, b2hex_i28

```
python experiments/open_learn.py --tag conv_dt0.05 --beta 1.2 --g0 1.1 --m 0.5 --taua 50.0 --tilt 0.1 --angle 13.0 --noise 0.02 --tauw 10000.0 --T 10000.0 --every 4 --dt 0.05 --L 200 --M 60 --seed 1 --shape smooth --geom disc --aniso 0.0 --aniso_angle 0.0 --six 0.0 --six_r0 0.0 --jitter 0.0 --jseed 7 --homeo 0.0 --tauh 1000.0 --eta 0.0 --eta_on 2000.0 --fb_every 10 --dir_seed 11 --init_angles 10 --ck 2000 --snap 50
```
Records: conv_dt0.05_i10

```
python experiments/open_learn.py --tag conv_dt0.1 --beta 1.2 --g0 1.1 --m 0.5 --taua 50.0 --tilt 0.1 --angle 13.0 --noise 0.02 --tauw 10000.0 --T 10000.0 --every 4 --dt 0.1 --L 200 --M 60 --seed 1 --shape smooth --geom disc --aniso 0.0 --aniso_angle 0.0 --six 0.0 --six_r0 0.0 --jitter 0.0 --jseed 7 --homeo 0.0 --tauh 1000.0 --eta 0.0 --eta_on 2000.0 --fb_every 10 --dir_seed 11 --init_angles 10 --ck 2000 --snap 50
```
Records: conv_dt0.1_i10

```
python experiments/open_learn.py --tag dband_ft10 --beta 0.0 --g0 1.1 --m 2.0 --taua 50.0 --tilt 0.05 --angle 13.0 --noise 0.02 --tauw 10000.0 --T 30000.0 --every 4 --L 200 --M 60 --seeds 2,3 --shape smooth --geom disc --aniso 0.0 --aniso_angle 0.0 --six 0.0 --six_r0 0.0 --jitter 0.0 --jseed 7 --eta 0.0 --eta_on 2000.0 --fb_every 10 --dir_seed 11 --ck 5000 --snap 50
```
Records: dband_ft10_s2, dband_ft10_s3

```
python experiments/open_learn.py --tag dband_ft --beta 0.0 --g0 1.1 --m 2.0 --taua 50.0 --tilt 0.05 --angle 13.0 --noise 0.02 --tauw 30000.0 --T 120000.0 --every 4 --L 200 --M 60 --seeds 1 --shape smooth --geom disc --ck 10000 --snap 50
```
Records: dband_ft_s1

```
python experiments/open_learn.py --tag dband_t --beta 0.0 --g0 1.1 --m 0.0 --taua 50.0 --tilt 0.1 --angle 13.0 --noise 0.02 --tauw 15000.0 --T 60000.0 --every 4 --L 200 --M 60 --seed 1 --shape smooth --geom disc --aniso 0.0 --aniso_angle 0.0 --six 0.0 --six_r0 0.0 --jitter 0.0 --jseed 7 --eta 0.0 --eta_on 2000.0 --fb_every 10 --dir_seed 11 --ck 5000 --snap 50
```
Records: dband_t

```
python experiments/open_learn.py --tag dbdir_t --beta 0.0 --g0 1.1 --m 0.0 --taua 50.0 --tilt 0.1 --angle 13.0 --noise 0.02 --tauw 10000.0 --T 30000.0 --every 4 --L 200 --M 60 --seeds 1,1,1,2,2,2 --shape smooth --geom disc --aniso 0.0 --aniso_angle 0.0 --six 0.0 --six_r0 0.0 --jitter 0.0 --jseed 7 --eta 0.0 --eta_on 2000.0 --fb_every 10 --dir_Rs 1,0.8,0.4,1,0.8,0.4 --dir_everys 500,500,2000,500,500,2000 --dir_seed 31 --ck 5000 --snap 50
```
Records: dbdir_t_R1_e500_s1, dbdir_t_R0.8_e500_s1, dbdir_t_R0.4_e2000_s1, dbdir_t_R1_e500_s2, dbdir_t_R0.8_e500_s2, dbdir_t_R0.4_e2000_s2

```
python experiments/open_learn.py --tag ddir_t_seed1 --beta 1.2 --g0 1.1 --m 0.0 --taua 50.0 --tilt 0.1 --angle 13.0 --noise 0.02 --tauw 10000.0 --T 30000.0 --every 4 --L 200 --M 60 --seeds 1,1,1 --shape smooth --geom disc --aniso 0.0 --aniso_angle 0.0 --six 0.0 --six_r0 0.0 --jitter 0.0 --jseed 7 --eta 0.0 --eta_on 2000.0 --fb_every 10 --dir_Rs 0.8,0.4,0.4 --dir_everys 500,500,2000 --dir_seed 12 --init_angles 15,15,15 --ck 5000 --snap 50
```
Records: ddir_t_seed1_R0.8_e500, ddir_t_seed1_R0.4_e500, ddir_t_seed1_R0.4_e2000

```
python experiments/open_learn.py --tag ddir_t_seed2 --beta 1.2 --g0 1.1 --m 0.0 --taua 50.0 --tilt 0.1 --angle 13.0 --noise 0.02 --tauw 10000.0 --T 30000.0 --every 4 --L 200 --M 60 --seeds 2,2,2,2 --shape smooth --geom disc --aniso 0.0 --aniso_angle 0.0 --six 0.0 --six_r0 0.0 --jitter 0.0 --jseed 7 --eta 0.0 --eta_on 2000.0 --fb_every 10 --dir_Rs 1,0.8,0.4,0.4 --dir_everys 500,500,500,2000 --dir_seed 15 --init_angles 15,15,15,15 --ck 5000 --snap 50
```
Records: ddir_t_seed2_R1_e500, ddir_t_seed2_R0.8_e500, ddir_t_seed2_R0.4_e500, ddir_t_seed2_R0.4_e2000

```
python experiments/open_learn.py --tag dhex_ftshort --beta 1.2 --g0 1.1 --m 2.0 --taua 50.0 --tilt 0.05 --angle 13.0 --noise 0.02 --tauw 3000.0 --T 12000.0 --every 4 --L 200 --M 60 --seeds 1,2,3,4 --shape smooth --geom disc --aniso 0.0 --aniso_angle 0.0 --six 0.0 --six_r0 0.0 --jitter 0.0 --jseed 7 --eta 0.0 --eta_on 2000.0 --fb_every 10 --dir_seed 11 --ck 2000 --snap 50
```
Records: dhex_ftshort_s1, dhex_ftshort_s2, dhex_ftshort_s3, dhex_ftshort_s4

```
python experiments/open_learn.py --tag dhex_t --beta 1.2 --g0 1.1 --m 0.0 --taua 50.0 --tilt 0.1 --angle 13.0 --noise 0.02 --tauw 15000.0 --T 60000.0 --every 4 --L 200 --M 60 --seeds 1,2,3,4 --shape smooth --geom disc --aniso 0.0 --aniso_angle 0.0 --six 0.0 --six_r0 0.0 --jitter 0.0 --jseed 7 --eta 0.0 --eta_on 2000.0 --fb_every 10 --dir_seed 11 --ck 5000 --snap 50
```
Records: dhex_t_s1, dhex_t_s2, dhex_t_s3, dhex_t_s4

```
python experiments/open_learn.py --tag dhex_tbig --beta 1.2 --g0 1.1 --m 0.0 --taua 50.0 --tilt 0.1 --angle 13.0 --noise 0.02 --tauw 10000.0 --T 30000.0 --every 4 --L 300 --M 60 --seed 1 --shape smooth --geom disc --aniso 0.0 --aniso_angle 0.0 --six 0.0 --six_r0 0.0 --jitter 0.0 --jseed 7 --eta 0.0 --eta_on 2000.0 --fb_every 10 --dir_seed 11 --init_angles 15 --ck 5000 --snap 50
```
Records: dhex_tbig_i15

```
python experiments/open_learn.py --tag dscan_ft --beta 1.2 --g0 1.1 --m 2.0 --taua 50.0 --tilt 0.05 --angle 13.0 --noise 0.02 --tauw 15000.0 --T 60000.0 --every 4 --L 200 --M 60 --seed 1 --shape smooth --geom disc --aniso 0.0 --aniso_angle 0.0 --six 0.0 --six_r0 0.0 --jitter 0.0 --jseed 7 --eta 0.0 --eta_on 2000.0 --fb_every 10 --dir_seed 11 --init_angles 5,10,15,20,25 --ck 5000 --snap 50
```
Records: dscan_ft_i5, dscan_ft_i10, dscan_ft_i15, dscan_ft_i20, dscan_ft_i25

```
python experiments/open_learn.py --tag dscan_t --beta 1.2 --g0 1.1 --m 0.0 --taua 50.0 --tilt 0.1 --angle 13.0 --noise 0.02 --tauw 10000.0 --T 30000.0 --every 4 --L 200 --M 60 --seed 1 --shape smooth --geom disc --aniso 0.0 --aniso_angle 0.0 --six 0.0 --six_r0 0.0 --jitter 0.0 --jseed 7 --eta 0.0 --eta_on 2000.0 --fb_every 10 --dir_seed 11 --init_angles 0,5,10,15 --ck 5000 --snap 50
```
Records: dscan_t_i0, dscan_t_i5, dscan_t_i10, dscan_t_i15

```
python experiments/open_learn.py --tag dscan_t --beta 1.2 --g0 1.1 --m 0.0 --taua 50.0 --tilt 0.1 --angle 13.0 --noise 0.02 --tauw 10000.0 --T 30000.0 --every 4 --L 200 --M 60 --seed 1 --shape smooth --geom disc --aniso 0.0 --aniso_angle 0.0 --six 0.0 --six_r0 0.0 --jitter 0.0 --jseed 7 --eta 0.0 --eta_on 2000.0 --fb_every 10 --dir_seed 11 --init_angles 20,25,30 --ck 5000 --snap 50
```
Records: dscan_t_i20, dscan_t_i25, dscan_t_i30

```
python experiments/open_learn.py --tag dstatic --beta 1.2 --g0 1.1 --m 0.0 --taua 50.0 --tilt 0.0 --angle 13.0 --noise 0.02 --tauw 3000.0 --T 9000.0 --every 4 --L 200 --M 60 --seeds 1,2,3,4,5 --shape smooth --geom disc --aniso 0.0 --aniso_angle 0.0 --six 0.0 --six_r0 0.0 --jitter 0.0 --jseed 7 --homeo 0.0 --tauh 1000.0 --eta 0.0 --eta_on 2000.0 --fb_every 10 --dir_seed 11 --ck 3000 --snap 50
```
Records: dstatic_s1, dstatic_s2, dstatic_s3, dstatic_s4, dstatic_s5

```
python experiments/open_learn.py --tag l15band --beta 0.0 --g0 1.1 --m 0.5 --taua 50.0 --tilt 0.1 --angle 13.0 --noise 0.02 --tauw 15000.0 --T 60000.0 --every 4 --dt 0.1 --L 200 --M 60 --seeds 1,2,6,8,12 --shape smooth --geom disc --aniso 0.0 --aniso_angle 0.0 --six 0.0 --six_r0 0.0 --jitter 0.0 --jseed 7 --homeo 0.0 --tauh 1000.0 --eta 0.0 --eta_on 2000.0 --fb_every 10 --dir_seed 11 --ck 5000 --snap 50
```
Records: l15band_s1, l15band_s2, l15band_s6, l15band_s8, l15band_s12

```
python experiments/open_learn.py --tag l15hex --beta 1.2 --g0 1.1 --m 0.5 --taua 50.0 --tilt 0.1 --angle 13.0 --noise 0.02 --tauw 15000.0 --T 60000.0 --every 4 --dt 0.1 --L 200 --M 60 --seed 1 --shape smooth --geom disc --aniso 0.0 --aniso_angle 0.0 --six 0.0 --six_r0 0.0 --jitter 0.0 --jseed 7 --homeo 0.0 --tauh 1000.0 --eta 0.0 --eta_on 2000.0 --fb_every 10 --dir_seed 11 --init_angles 2,20,22.5,28 --ck 5000 --snap 50
```
Records: l15hex_i2, l15hex_i20, l15hex_i22.5, l15hex_i28

```
python experiments/open_learn.py --tag l15hex --beta 1.2 --g0 1.1 --m 0.5 --taua 50.0 --tilt 0.1 --angle 13.0 --noise 0.02 --tauw 15000.0 --T 60000.0 --every 4 --dt 0.1 --L 200 --M 60 --seed 1 --shape smooth --geom disc --aniso 0.0 --aniso_angle 0.0 --six 0.0 --six_r0 0.0 --jitter 0.0 --jseed 7 --homeo 0.0 --tauh 1000.0 --eta 0.0 --eta_on 2000.0 --fb_every 10 --dir_seed 11 --init_angles 4,25 --ck 5000 --snap 50
```
Records: l15hex_i4, l15hex_i25

```
python experiments/open_learn.py --tag oband_ft_s1 --beta 0.0 --g0 1.1 --m 2.0 --taua 50.0 --tilt 0.05 --angle 13.0 --noise 0.02 --tauw 30000.0 --T 120000.0 --every 4 --L 200 --M 20 --seed 1 --ck 10000 --snap 50
```
Records: oband_ft_s1

```
python experiments/open_learn.py --tag ohex_f_s1 --beta 1.2 --g0 1.1 --m 2.0 --taua 50.0 --tilt 0.0 --angle 13.0 --noise 0.02 --tauw 30000.0 --T 120000.0 --every 4 --L 200 --M 20 --seed 1 --ck 10000 --snap 50
```
Records: ohex_f_s1

```
python experiments/open_learn.py --tag ohex_ft_s1 --beta 1.2 --g0 1.1 --m 2.0 --taua 50.0 --tilt 0.05 --angle 13.0 --noise 0.02 --tauw 30000.0 --T 120000.0 --every 4 --L 200 --M 20 --seed 1 --ck 10000 --snap 50
```
Records: ohex_ft_s1

```
python experiments/open_learn.py --tag ohex_ft_s2 --beta 1.2 --g0 1.1 --m 2.0 --taua 50.0 --tilt 0.05 --angle 13.0 --noise 0.02 --tauw 30000.0 --T 120000.0 --every 4 --L 200 --M 20 --seed 2 --ck 10000 --snap 50
```
Records: ohex_ft_s2

```
python experiments/open_learn.py --tag ohex_ft_s3 --beta 1.2 --g0 1.1 --m 2.0 --taua 50.0 --tilt 0.05 --angle 13.0 --noise 0.02 --tauw 30000.0 --T 120000.0 --every 4 --L 200 --M 20 --seed 3 --ck 10000 --snap 50
```
Records: ohex_ft_s3

```
python experiments/open_learn.py --tag ohex_ft_wide_s1 --beta 1.2 --g0 1.1 --m 2.0 --taua 50.0 --tilt 0.05 --angle 13.0 --noise 0.02 --tauw 30000.0 --T 120000.0 --every 4 --L 200 --M 60 --seed 1 --ck 10000 --snap 50
```
Records: ohex_ft_wide_s1

```
python experiments/open_learn.py --tag rband --beta 0.0 --g0 1.1 --m 0.5 --taua 50.0 --noise 0.02 --tauw 10000.0 --T 30000.0 --every 4 --L 200 --M 60 --seeds 1,2,1,2 --angles 13,13,13,13 --tilts 0.05,0.05,0.1,0.1 --shape smooth --geom disc --aniso 0.0 --aniso_angle 0.0 --six 0.0 --six_r0 0.0 --jitter 0.0 --jseed 7 --homeo 0.0 --tauh 1000.0 --eta 0.0 --eta_on 2000.0 --fb_every 10 --dir_seed 11 --ck 5000 --snap 50
```
Records: rband_a13_t0.05_s1, rband_a13_t0.05_s2, rband_a13_t0.1_s1, rband_a13_t0.1_s2

```
python experiments/open_learn.py --tag rhex --beta 1.2 --g0 1.1 --m 0.5 --taua 50.0 --noise 0.02 --tauw 10000.0 --T 30000.0 --every 4 --L 200 --M 60 --seeds 1,2,1,2 --angles 13,13,13,13 --tilts 0.05,0.05,0.1,0.1 --shape smooth --geom disc --aniso 0.0 --aniso_angle 0.0 --six 0.0 --six_r0 0.0 --jitter 0.0 --jseed 7 --homeo 0.0 --tauh 1000.0 --eta 0.0 --eta_on 2000.0 --fb_every 10 --dir_seed 11 --ck 5000 --snap 50
```
Records: rhex_a13_t0.05_s1, rhex_a13_t0.05_s2, rhex_a13_t0.1_s1, rhex_a13_t0.1_s2

```
python experiments/open_learn.py --tag rsq_sharp --beta 1.2 --g0 1.1 --m 0.5 --taua 50.0 --tilt 0.1 --angle 13.0 --noise 0.02 --tauw 10000.0 --T 30000.0 --every 4 --L 200 --M 20 --seeds 1,2 --shape cos --geom square --aniso 0.0 --aniso_angle 0.0 --six 0.0 --six_r0 0.0 --jitter 0.0 --jseed 7 --homeo 0.0 --tauh 1000.0 --eta 0.0 --eta_on 2000.0 --fb_every 10 --dir_seed 11 --ck 5000 --snap 50
```
Records: rsq_sharp_s1, rsq_sharp_s2

```
python experiments/open_learn.py --tag s20band --beta 0.0 --g0 1.1 --m 0.5 --taua 50.0 --tilt 0.1 --angle 13.0 --noise 0.02 --tauw 10000.0 --T 30000.0 --every 4 --dt 0.1 --L 200 --M 60 --seeds 1,2,3,4,5 --shape smooth --geom disc --aniso 0.0 --aniso_angle 0.0 --six 0.0 --six_r0 0.0 --jitter 0.0 --jseed 7 --homeo 0.0 --tauh 1000.0 --eta 0.0 --eta_on 2000.0 --fb_every 10 --dir_seed 11 --ck 5000 --snap 50
```
Records: s20band_s1, s20band_s2, s20band_s3, s20band_s4, s20band_s5

```
python experiments/open_learn.py --tag s20band --beta 0.0 --g0 1.1 --m 0.5 --taua 50.0 --tilt 0.1 --angle 13.0 --noise 0.02 --tauw 10000.0 --T 30000.0 --every 4 --dt 0.1 --L 200 --M 60 --seeds 6,7,8,9,10 --shape smooth --geom disc --aniso 0.0 --aniso_angle 0.0 --six 0.0 --six_r0 0.0 --jitter 0.0 --jseed 7 --homeo 0.0 --tauh 1000.0 --eta 0.0 --eta_on 2000.0 --fb_every 10 --dir_seed 11 --ck 5000 --snap 50
```
Records: s20band_s6, s20band_s7, s20band_s8, s20band_s9, s20band_s10

```
python experiments/open_learn.py --tag s20band --beta 0.0 --g0 1.1 --m 0.5 --taua 50.0 --tilt 0.1 --angle 13.0 --noise 0.02 --tauw 10000.0 --T 30000.0 --every 4 --dt 0.1 --L 200 --M 60 --seeds 11,12,13,14,15 --shape smooth --geom disc --aniso 0.0 --aniso_angle 0.0 --six 0.0 --six_r0 0.0 --jitter 0.0 --jseed 7 --homeo 0.0 --tauh 1000.0 --eta 0.0 --eta_on 2000.0 --fb_every 10 --dir_seed 11 --ck 5000 --snap 50
```
Records: s20band_s11, s20band_s12, s20band_s13, s20band_s14, s20band_s15

```
python experiments/open_learn.py --tag s20band --beta 0.0 --g0 1.1 --m 0.5 --taua 50.0 --tilt 0.1 --angle 13.0 --noise 0.02 --tauw 10000.0 --T 30000.0 --every 4 --dt 0.1 --L 200 --M 60 --seeds 16,17,18,19,20 --shape smooth --geom disc --aniso 0.0 --aniso_angle 0.0 --six 0.0 --six_r0 0.0 --jitter 0.0 --jseed 7 --homeo 0.0 --tauh 1000.0 --eta 0.0 --eta_on 2000.0 --fb_every 10 --dir_seed 11 --ck 5000 --snap 50
```
Records: s20band_s16, s20band_s17, s20band_s18, s20band_s19, s20band_s20

```
python experiments/open_learn.py --tag s20hex --beta 1.2 --g0 1.1 --m 0.5 --taua 50.0 --tilt 0.1 --angle 13.0 --noise 0.02 --tauw 10000.0 --T 30000.0 --every 4 --dt 0.1 --L 200 --M 60 --seeds 1,2,3,4,5 --shape smooth --geom disc --aniso 0.0 --aniso_angle 0.0 --six 0.0 --six_r0 0.0 --jitter 0.0 --jseed 7 --homeo 0.0 --tauh 1000.0 --eta 0.0 --eta_on 2000.0 --fb_every 10 --dir_seed 11 --ck 5000 --snap 50
```
Records: s20hex_s1, s20hex_s2, s20hex_s3, s20hex_s4, s20hex_s5

```
python experiments/open_learn.py --tag s20hex --beta 1.2 --g0 1.1 --m 0.5 --taua 50.0 --tilt 0.1 --angle 13.0 --noise 0.02 --tauw 10000.0 --T 30000.0 --every 4 --dt 0.1 --L 200 --M 60 --seeds 6,7,8,9,10 --shape smooth --geom disc --aniso 0.0 --aniso_angle 0.0 --six 0.0 --six_r0 0.0 --jitter 0.0 --jseed 7 --homeo 0.0 --tauh 1000.0 --eta 0.0 --eta_on 2000.0 --fb_every 10 --dir_seed 11 --ck 5000 --snap 50
```
Records: s20hex_s6, s20hex_s7, s20hex_s8, s20hex_s9, s20hex_s10

```
python experiments/open_learn.py --tag s20hex --beta 1.2 --g0 1.1 --m 0.5 --taua 50.0 --tilt 0.1 --angle 13.0 --noise 0.02 --tauw 10000.0 --T 30000.0 --every 4 --L 200 --M 60 --seeds 11,12,13,14,15 --shape smooth --geom disc --aniso 0.0 --aniso_angle 0.0 --six 0.0 --six_r0 0.0 --jitter 0.0 --jseed 7 --homeo 0.0 --tauh 1000.0 --eta 0.0 --eta_on 2000.0 --fb_every 10 --dir_seed 11 --ck 5000 --snap 50
```
Records: s20hex_s11, s20hex_s12, s20hex_s13, s20hex_s14, s20hex_s15

```
python experiments/open_learn.py --tag s20hex --beta 1.2 --g0 1.1 --m 0.5 --taua 50.0 --tilt 0.1 --angle 13.0 --noise 0.02 --tauw 10000.0 --T 30000.0 --every 4 --L 200 --M 60 --seeds 16,17,18,19,20 --shape smooth --geom disc --aniso 0.0 --aniso_angle 0.0 --six 0.0 --six_r0 0.0 --jitter 0.0 --jseed 7 --homeo 0.0 --tauh 1000.0 --eta 0.0 --eta_on 2000.0 --fb_every 10 --dir_seed 11 --ck 5000 --snap 50
```
Records: s20hex_s16, s20hex_s17, s20hex_s18, s20hex_s19, s20hex_s20

### Further learning runs (jitter series, plain Hebbian control)

The same rule for the tags. The runs of one seed (`--seed 1`) write the bare tag. The plain Hebbian control uses `open_learn_hebb.py`, which takes the same arguments and the added `--rule`.

```
python experiments/open_learn_hebb.py --tag L15bandRHS --rule hebb_sub --beta 0.0 --g0 1.1 --m 0.5 --taua 50.0 --tilt 0.1 --angle 13.0 --noise 0.02 --tauw 15000.0 --T 60000.0 --every 4 --dt 0.1 --L 200 --M 60 --seeds 21,22,23,24,25 --shape smooth --geom disc --aniso 0.0 --aniso_angle 0.0 --six 0.0 --six_r0 0.0 --jitter 0.0 --jseed 7 --homeo 0.0 --tauh 1000.0 --eta 0.0 --eta_on 2000.0 --fb_every 10 --dir_seed 11 --ck 5000 --snap 50
```
Records: L15bandRHS_s21, L15bandRHS_s22, L15bandRHS_s23, L15bandRHS_s24, L15bandRHS_s25

```
python experiments/open_learn_hebb.py --tag L15hexHS --rule hebb_sub --beta 1.2 --g0 1.1 --m 0.5 --taua 50.0 --tilt 0.1 --angle 13.0 --noise 0.02 --tauw 15000.0 --T 60000.0 --every 4 --dt 0.1 --L 200 --M 60 --seeds 21,22,23,24,25 --shape smooth --geom disc --aniso 0.0 --aniso_angle 0.0 --six 0.0 --six_r0 0.0 --jitter 0.0 --jseed 7 --homeo 0.0 --tauh 1000.0 --eta 0.0 --eta_on 2000.0 --fb_every 10 --dir_seed 11 --ck 5000 --snap 50
```
Records: L15hexHS_s21, L15hexHS_s22, L15hexHS_s23, L15hexHS_s24, L15hexHS_s25

```
python experiments/open_learn.py --tag hjitL_band --beta 0.0 --g0 1.1 --m 0.5 --taua 50.0 --tilt 0.2 --angle 13.0 --noise 0.02 --tauw 10000.0 --T 20000.0 --every 4 --L 200 --M 60 --seed 1 --shape smooth --geom disc --aniso 0.0 --aniso_angle 0.0 --six 0.0 --six_r0 0.0 --jitter 0.2 --jseed 7 --homeo 1.0 --tauh 1000.0 --eta 0.0 --eta_on 2000.0 --fb_every 10 --dir_seed 11 --ck 5000 --snap 50
```
Records: hjitL_band

```
python experiments/open_learn.py --tag hjitL_hex --beta 1.2 --g0 1.1 --m 0.0 --taua 50.0 --tilt 0.2 --angle 13.0 --noise 0.02 --tauw 10000.0 --T 30000.0 --every 4 --L 200 --M 60 --seed 1 --shape smooth --geom disc --aniso 0.0 --aniso_angle 0.0 --six 0.0 --six_r0 0.0 --jitter 0.2 --jseed 7 --homeo 1.0 --tauh 1000.0 --eta 0.0 --eta_on 2000.0 --fb_every 10 --dir_seed 11 --ck 5000 --snap 50
```
Records: hjitL_hex

```
python experiments/open_learn.py --tag hjitt02 --beta 1.2 --g0 1.1 --m 0.0 --taua 50.0 --tilt 0.1 --angle 13.0 --noise 0.02 --tauw 10000.0 --T 6000.0 --every 4 --L 200 --M 60 --seed 1 --shape smooth --geom disc --aniso 0.0 --aniso_angle 0.0 --six 0.0 --six_r0 0.0 --jitter 0.2 --jseed 7 --homeo 1.0 --tauh 1000.0 --eta 0.0 --eta_on 2000.0 --fb_every 10 --dir_seed 11 --ck 2000 --snap 50
```
Records: hjitt02

```
python experiments/open_learn.py --tag hjitt02t02 --beta 1.2 --g0 1.1 --m 0.0 --taua 50.0 --tilt 0.2 --angle 13.0 --noise 0.02 --tauw 10000.0 --T 6000.0 --every 4 --L 200 --M 60 --seed 1 --shape smooth --geom disc --aniso 0.0 --aniso_angle 0.0 --six 0.0 --six_r0 0.0 --jitter 0.2 --jseed 7 --homeo 1.0 --tauh 1000.0 --eta 0.0 --eta_on 2000.0 --fb_every 10 --dir_seed 11 --ck 2000 --snap 50
```
Records: hjitt02t02

```
python experiments/open_learn.py --tag jitt005 --beta 1.2 --g0 1.1 --m 0.0 --taua 50.0 --tilt 0.1 --angle 13.0 --noise 0.02 --tauw 10000.0 --T 6000.0 --every 4 --L 200 --M 60 --seed 1 --shape smooth --geom disc --aniso 0.0 --aniso_angle 0.0 --six 0.0 --six_r0 0.0 --jitter 0.05 --jseed 7 --eta 0.0 --eta_on 2000.0 --fb_every 10 --dir_seed 11 --ck 2000 --snap 50
```
Records: jitt005

```
python experiments/open_learn.py --tag jitt02 --beta 1.2 --g0 1.1 --m 0.0 --taua 50.0 --tilt 0.1 --angle 13.0 --noise 0.02 --tauw 10000.0 --T 6000.0 --every 4 --L 200 --M 60 --seed 1 --shape smooth --geom disc --aniso 0.0 --aniso_angle 0.0 --six 0.0 --six_r0 0.0 --jitter 0.2 --jseed 7 --eta 0.0 --eta_on 2000.0 --fb_every 10 --dir_seed 11 --ck 2000 --snap 50
```
Records: jitt02

```
python experiments/open_learn.py --tag jitt02t03 --beta 1.2 --g0 1.1 --m 0.0 --taua 50.0 --tilt 0.3 --angle 13.0 --noise 0.02 --tauw 10000.0 --T 6000.0 --every 4 --L 200 --M 60 --seed 1 --shape smooth --geom disc --aniso 0.0 --aniso_angle 0.0 --six 0.0 --six_r0 0.0 --jitter 0.2 --jseed 7 --eta 0.0 --eta_on 2000.0 --fb_every 10 --dir_seed 11 --ck 2000 --snap 50
```
Records: jitt02t03

```
python experiments/open_learn.py --tag jitt05 --beta 1.2 --g0 1.1 --m 0.0 --taua 50.0 --tilt 0.1 --angle 13.0 --noise 0.02 --tauw 10000.0 --T 6000.0 --every 4 --L 200 --M 60 --seed 1 --shape smooth --geom disc --aniso 0.0 --aniso_angle 0.0 --six 0.0 --six_r0 0.0 --jitter 0.5 --jseed 7 --eta 0.0 --eta_on 2000.0 --fb_every 10 --dir_seed 11 --ck 2000 --snap 50
```
Records: jitt05

```
python experiments/open_learn.py --tag jittft02 --beta 1.2 --g0 1.1 --m 2.0 --taua 50.0 --tilt 0.05 --angle 13.0 --noise 0.02 --tauw 10000.0 --T 6000.0 --every 4 --L 200 --M 60 --seed 1 --shape smooth --geom disc --aniso 0.0 --aniso_angle 0.0 --six 0.0 --six_r0 0.0 --jitter 0.2 --jseed 7 --eta 0.0 --eta_on 2000.0 --fb_every 10 --dir_seed 11 --ck 2000 --snap 50
```
Records: jittft02

```
python experiments/open_learn.py --tag jittft05t01 --beta 1.2 --g0 1.1 --m 2.0 --taua 50.0 --tilt 0.1 --angle 13.0 --noise 0.02 --tauw 10000.0 --T 6000.0 --every 4 --L 200 --M 60 --seed 1 --shape smooth --geom disc --aniso 0.0 --aniso_angle 0.0 --six 0.0 --six_r0 0.0 --jitter 0.5 --jseed 7 --eta 0.0 --eta_on 2000.0 --fb_every 10 --dir_seed 11 --ck 2000 --snap 50
```
Records: jittft05t01

```
python experiments/open_learn.py --tag rjit_band_j0.05 --beta 0.0 --g0 1.1 --m 0.5 --taua 50.0 --tilt 0.1 --angle 13.0 --noise 0.02 --tauw 10000.0 --T 20000.0 --every 4 --dt 0.1 --L 200 --M 60 --seed 1 --shape smooth --geom disc --aniso 0.0 --aniso_angle 0.0 --six 0.0 --six_r0 0.0 --jitter 0.05 --jseed 7 --homeo 0.0 --tauh 1000.0 --eta 0.0 --eta_on 2000.0 --fb_every 10 --dir_seed 11 --ck 5000 --snap 50
```
Records: rjit_band_j0.05

```
python experiments/open_learn.py --tag rjit_band_j0.1 --beta 0.0 --g0 1.1 --m 0.5 --taua 50.0 --tilt 0.1 --angle 13.0 --noise 0.02 --tauw 10000.0 --T 20000.0 --every 4 --dt 0.1 --L 200 --M 60 --seed 1 --shape smooth --geom disc --aniso 0.0 --aniso_angle 0.0 --six 0.0 --six_r0 0.0 --jitter 0.1 --jseed 7 --homeo 0.0 --tauh 1000.0 --eta 0.0 --eta_on 2000.0 --fb_every 10 --dir_seed 11 --ck 5000 --snap 50
```
Records: rjit_band_j0.1


### Tests of the learned connectivity (experiments/open_test.py)

221 records, 11 distinct argument sets; each command is written for the first network of its group; the other records of the group differ only in `--tag`. Records are `open_test_<tag>.json`; those with `--settle` were written by `open_test_long.py`.

```
python experiments/open_test.py --tag L15bandR_s36 --beta 0.0 --g 1.1 --starts 400 --drag 24 --eps 0.2 --dt 0.2 --seed 2001 --chunk 128
```
Records: band15air/open_test_L15bandR_s36.json, band15air/open_test_L15bandR_s37.json, band15air/open_test_L15bandR_s38.json, band15air/open_test_L15bandR_s39.json, band15air/open_test_L15bandR_s40.json, hebb_norm/open_test_L15bandRHS_s21.json, hebb_norm/open_test_L15bandRHS_s22.json, hebb_norm/open_test_L15bandRHS_s23.json, hebb_norm/open_test_L15bandRHS_s24.json, hebb_norm/open_test_L15bandRHS_s25.json, open_test_L15band_s21.json, open_test_L15band_s22.json, open_test_L15band_s23.json, open_test_L15band_s24.json, open_test_L15band_s25.json, open_test_L15band_s26.json, open_test_L15band_s27.json, open_test_L15band_s28.json, open_test_L15band_s29.json, open_test_L15band_s30.json, open_test_L15band_s31.json, open_test_L15band_s32.json, open_test_L15band_s33.json, open_test_L15band_s34.json, open_test_L15band_s35.json, open_test_L15band_s36.json, open_test_L15band_s37.json, open_test_L15band_s38.json, open_test_L15band_s39.json, open_test_L15band_s40.json, open_test_L60band_s30.json, open_test_L60band_s33.json, open_test_L60band_s36.json, open_test_L60band_s37.json, open_test_L60band_s39.json, open_test_b2band_s1.json, open_test_b2band_s2.json, open_test_b2band_s8.json, open_test_b2band_s12.json, open_test_b2band_s13.json, open_test_b15band_s1.json, open_test_b15band_s2.json, open_test_b15band_s8.json, open_test_b15band_s12.json, open_test_b15band_s13.json, open_test_dband_ft10_s2.json, open_test_dband_ft10_s3.json, open_test_dband_ft_s1.json, open_test_dband_t.json, open_test_hjitL_band.json, open_test_l15band_s1.json, open_test_l15band_s2.json, open_test_l15band_s6.json, open_test_l15band_s8.json, open_test_l15band_s12.json, open_test_rband_a13_t0.1_s1.json, open_test_rjit_band_j0.1.json, open_test_rjit_band_j0.05.json, open_test_s20band_s1.json, open_test_s20band_s2.json, open_test_s20band_s3.json, open_test_s20band_s4.json, open_test_s20band_s5.json, open_test_s20band_s6.json, open_test_s20band_s7.json, open_test_s20band_s8.json, open_test_s20band_s9.json, open_test_s20band_s10.json, open_test_s20band_s11.json, open_test_s20band_s12.json, open_test_s20band_s13.json, open_test_s20band_s14.json, open_test_s20band_s15.json, open_test_s20band_s16.json, open_test_s20band_s17.json, open_test_s20band_s18.json, open_test_s20band_s19.json, open_test_s20band_s20.json, wm_band15/open_test_L15bandR_s26.json, wm_band15/open_test_L15bandR_s27.json, wm_band15/open_test_L15bandR_s28.json, wm_band15/open_test_L15bandR_s29.json, wm_band15/open_test_L15bandR_s30.json, wm_band15/open_test_L15bandR_s31.json, wm_band15/open_test_L15bandR_s32.json, wm_band15/open_test_L15bandR_s33.json, wm_band15/open_test_L15bandR_s34.json, wm_band15/open_test_L15bandR_s35.json

```
python experiments/open_test.py --tag L15hexHS_s21 --beta 1.2 --g 1.1 --starts 400 --drag 24 --eps 0.2 --dt 0.2 --seed 2001 --chunk 128
```
Records: hebb_norm/open_test_L15hexHS_s21.json, hebb_norm/open_test_L15hexHS_s22.json, hebb_norm/open_test_L15hexHS_s23.json, hebb_norm/open_test_L15hexHS_s24.json, hebb_norm/open_test_L15hexHS_s25.json, mini_more/open_test_L15hex_s41.json, mini_more/open_test_L15hex_s42.json, mini_more/open_test_L15hex_s43.json, mini_more/open_test_L15hex_s44.json, mini_more/open_test_L15hex_s45.json, mini_more/open_test_L15hex_s46.json, mini_more/open_test_L15hex_s47.json, mini_more/open_test_L15hex_s48.json, mini_more/open_test_L15hex_s49.json, mini_more/open_test_L15hex_s50.json, mini_more/open_test_L15hex_s51.json, mini_more/open_test_L15hex_s52.json, mini_more/open_test_L15hex_s53.json, mini_more/open_test_L15hex_s54.json, mini_more/open_test_L15hex_s55.json, mini_more/open_test_L15hex_s56.json, mini_more/open_test_L15hex_s57.json, mini_more/open_test_L15hex_s58.json, mini_more/open_test_L15hex_s59.json, mini_more/open_test_L15hex_s60.json, open_test_L15dt05_s21.json, open_test_L15dt10_s21.json, open_test_L15hex_s21.json, open_test_L15hex_s22.json, open_test_L15hex_s23.json, open_test_L15hex_s24.json, open_test_L15hex_s25.json, open_test_L15hex_s26.json, open_test_L15hex_s27.json, open_test_L15hex_s28.json, open_test_L15hex_s29.json, open_test_L15hex_s30.json, open_test_L15hex_s31.json, open_test_L15hex_s32.json, open_test_L15hex_s33.json, open_test_L15hex_s34.json, open_test_L15hex_s35.json, open_test_L15hex_s36.json, open_test_L15hex_s37.json, open_test_L15hex_s38.json, open_test_L15hex_s39.json, open_test_L15hex_s40.json, open_test_L30hex_s25.json, open_test_L30hex_s29.json, open_test_L30hex_s30.json, open_test_L30hex_s31.json, open_test_L30hex_s36.json, open_test_L30hex_s38.json, open_test_L60hex_s25.json, open_test_L60hex_s29.json, open_test_L60hex_s30.json, open_test_L60hex_s31.json, open_test_L60hex_s36.json, open_test_L60hex_s38.json, open_test_ddir2_R0.4_e500.json, open_test_ddir2_R0.8_e500.json, open_test_dhex_ftsix_s1.json, open_test_dhex_ftsix_s2.json, open_test_dhex_ftsix_s3.json, open_test_dhex_t_s1.json, open_test_dhex_t_s2.json, open_test_dhex_t_s3.json, open_test_dhex_t_s4.json, open_test_dhex_tbig_i15.json, open_test_dhex_tsix_s1.json, open_test_dhex_tsix_s2.json, open_test_dhex_tsixbig_s1.json, open_test_dhex_tsixlong_s1.json, open_test_dscan_ft_i5.json, open_test_dscan_ft_i10.json, open_test_dscan_ft_i15.json, open_test_dscan_ft_i20.json, open_test_dscan_ft_i25.json, open_test_dscan_t_i0.json, open_test_dscan_t_i15.json, open_test_dscan_t_i30.json, open_test_dsixmore_a13_t0.05_s4.json, open_test_dsixmore_a13_t0.05_s5.json, open_test_dsixmore_a13_t0.05_s6.json, open_test_dsixmore_a13_t0_s1.json, open_test_hjitL_hex.json, open_test_ohex_ft_wide_s1.json, open_test_rsq_sharp_s1.json, open_test_rsq_sharp_s2.json, open_test_s20hex_s1.json, open_test_s20hex_s2.json, open_test_s20hex_s3.json, open_test_s20hex_s4.json, open_test_s20hex_s5.json, open_test_s20hex_s6.json, open_test_s20hex_s7.json, open_test_s20hex_s8.json, open_test_s20hex_s9.json, open_test_s20hex_s10.json, open_test_s20hex_s11.json, open_test_s20hex_s12.json, open_test_s20hex_s13.json, open_test_s20hex_s14.json, open_test_s20hex_s15.json, open_test_s20hex_s16.json, open_test_s20hex_s17.json, open_test_s20hex_s18.json, open_test_s20hex_s19.json, open_test_s20hex_s20.json

```
python experiments/open_test.py --tag Q2_band_cov --beta 0.0 --g 1.1 --starts 60 --drag 8 --eps 0.2 --dt 0.2 --seed 2001 --chunk 128
```
Records: hebb_norm/quick2/open_test_Q2_band_cov.json, hebb_norm/quick2/open_test_Q2_band_hebb_div.json, hebb_norm/quick2/open_test_Q2_band_hebb_sub.json

```
python experiments/open_test.py --tag Q2_hex_cov --beta 1.2 --g 1.1 --starts 60 --drag 8 --eps 0.2 --dt 0.2 --seed 2001 --chunk 128
```
Records: hebb_norm/quick2/open_test_Q2_hex_cov.json, hebb_norm/quick2/open_test_Q2_hex_hebb_div.json, hebb_norm/quick2/open_test_Q2_hex_hebb_sub.json

```
python experiments/open_test_long.py --tag Q2_band_cov --beta 0.0 --g 1.1 --starts 60 --drag 8 --eps 0.2 --dt 0.2 --seed 2001 --chunk 128 --settle 800.0
```
Records: hebb_norm/quick2_long/open_test_Q2_band_cov.json, hebb_norm/quick2_long/open_test_Q2_band_hebb_div.json, hebb_norm/quick2_long/open_test_Q2_band_hebb_sub.json

```
python experiments/open_test_long.py --tag Q2_hex_cov --beta 1.2 --g 1.1 --starts 60 --drag 8 --eps 0.2 --dt 0.2 --seed 2001 --chunk 128 --settle 800.0
```
Records: hebb_norm/quick2_long/open_test_Q2_hex_cov.json, hebb_norm/quick2_long/open_test_Q2_hex_hebb_div.json, hebb_norm/quick2_long/open_test_Q2_hex_hebb_sub.json

```
python experiments/open_test.py --tag L15hexb0.3_s21 --beta 0.3 --g 1.1 --starts 400 --drag 24 --eps 0.2 --dt 0.2 --seed 2001 --chunk 128
```
Records: open_test_L15hexb0.3_s21.json, open_test_L15hexb0.3_s22.json, open_test_L15hexb0.3_s23.json

```
python experiments/open_test.py --tag L15hexb0.6_s21 --beta 0.6 --g 1.1 --starts 400 --drag 24 --eps 0.2 --dt 0.2 --seed 2001 --chunk 128
```
Records: open_test_L15hexb0.6_s21.json, open_test_L15hexb0.6_s22.json, open_test_L15hexb0.6_s23.json

```
python experiments/open_test.py --tag oalign1 --beta 1.2 --g 1.1 --starts 8 --drag 4 --eps 0.2 --dt 0.2 --seed 2001 --chunk 8
```
Records: open_test_oalign1.json

```
python experiments/open_test.py --tag oband_ft_s1 --beta 0.0 --g 1.1 --starts 128 --drag 24 --eps 0.2 --dt 0.2 --seed 2001 --chunk 128
```
Records: open_test_oband_ft_s1.json

```
python experiments/open_test.py --tag ohex_f_s1 --beta 1.2 --g 1.1 --starts 128 --drag 24 --eps 0.2 --dt 0.2 --seed 2001 --chunk 128
```
Records: open_test_ohex_f_s1.json, open_test_ohex_ft_s1.json, open_test_ohex_ft_s2.json, open_test_ohex_ft_s3.json

### Two-dimensional drive test (experiments/open_drive2d.py)

144 records, 4 distinct argument sets; records are `open_drive2d_<tag>.json`.

```
python experiments/open_drive2d.py --tag L15hexHS_s21 --eps 0.2 --vin 0.05 --T 6000.0 --starts 4 --path line --turn 0.05 --dt 0.2
```
Records: hebb_norm/open_drive2d_L15hexHS_s21.json, hebb_norm/open_drive2d_L15hexHS_s22.json, hebb_norm/open_drive2d_L15hexHS_s23.json, hebb_norm/open_drive2d_L15hexHS_s24.json, hebb_norm/open_drive2d_L15hexHS_s25.json, mini_more/open_drive2d_L15hex_s41.json, mini_more/open_drive2d_L15hex_s42.json, mini_more/open_drive2d_L15hex_s43.json, mini_more/open_drive2d_L15hex_s44.json, mini_more/open_drive2d_L15hex_s45.json, mini_more/open_drive2d_L15hex_s46.json, mini_more/open_drive2d_L15hex_s47.json, mini_more/open_drive2d_L15hex_s48.json, mini_more/open_drive2d_L15hex_s49.json, mini_more/open_drive2d_L15hex_s50.json, mini_more/open_drive2d_L15hex_s51.json, mini_more/open_drive2d_L15hex_s52.json, mini_more/open_drive2d_L15hex_s53.json, mini_more/open_drive2d_L15hex_s54.json, mini_more/open_drive2d_L15hex_s55.json, mini_more/open_drive2d_L15hex_s56.json, mini_more/open_drive2d_L15hex_s57.json, mini_more/open_drive2d_L15hex_s58.json, mini_more/open_drive2d_L15hex_s59.json, mini_more/open_drive2d_L15hex_s60.json, open_drive2d_L15dt05_s21.json, open_drive2d_L15dt10_s21.json, open_drive2d_L15hex_s21.json, open_drive2d_L15hex_s22.json, open_drive2d_L15hex_s23.json, open_drive2d_L15hex_s24.json, open_drive2d_L15hex_s25.json, open_drive2d_L15hex_s26.json, open_drive2d_L15hex_s27.json, open_drive2d_L15hex_s28.json, open_drive2d_L15hex_s29.json, open_drive2d_L15hex_s30.json, open_drive2d_L15hex_s31.json, open_drive2d_L15hex_s32.json, open_drive2d_L15hex_s33.json, open_drive2d_L15hex_s34.json, open_drive2d_L15hex_s35.json, open_drive2d_L15hex_s36.json, open_drive2d_L15hex_s37.json, open_drive2d_L15hex_s38.json, open_drive2d_L15hex_s39.json, open_drive2d_L15hex_s40.json, open_drive2d_L15hexb0.3_s21.json, open_drive2d_L15hexb0.3_s22.json, open_drive2d_L15hexb0.3_s23.json, open_drive2d_L15hexb0.6_s21.json, open_drive2d_L15hexb0.6_s22.json, open_drive2d_L15hexb0.6_s23.json, open_drive2d_L30hex_s25.json, open_drive2d_L30hex_s29.json, open_drive2d_L30hex_s30.json, open_drive2d_L30hex_s31.json, open_drive2d_L30hex_s36.json, open_drive2d_L30hex_s38.json, open_drive2d_L60hex_s25.json, open_drive2d_L60hex_s29.json, open_drive2d_L60hex_s30.json, open_drive2d_L60hex_s31.json, open_drive2d_L60hex_s36.json, open_drive2d_L60hex_s38.json, open_drive2d_rsq_sharp_s1.json, open_drive2d_rsq_sharp_s2.json, open_drive2d_s20hex_s1.json, open_drive2d_s20hex_s2.json, open_drive2d_s20hex_s3.json, open_drive2d_s20hex_s4.json, open_drive2d_s20hex_s5.json, open_drive2d_s20hex_s6.json, open_drive2d_s20hex_s7.json, open_drive2d_s20hex_s8.json, open_drive2d_s20hex_s9.json, open_drive2d_s20hex_s10.json, open_drive2d_s20hex_s11.json, open_drive2d_s20hex_s12.json, open_drive2d_s20hex_s13.json, open_drive2d_s20hex_s14.json, open_drive2d_s20hex_s15.json, open_drive2d_s20hex_s16.json, open_drive2d_s20hex_s17.json, open_drive2d_s20hex_s17_nooverlap.json, open_drive2d_s20hex_s18.json, open_drive2d_s20hex_s19.json, open_drive2d_s20hex_s20.json

```
python experiments/open_drive2d.py --tag b2hex_i2 --eps 0.2 --vin 0.05 --T 2000.0 --starts 4 --path line --turn 0.05 --out _scr --dt 0.2
```
Records: open_drive2d_b2hex_i2_scr.json, open_drive2d_b2hex_i4_scr.json, open_drive2d_b2hex_i20_scr.json, open_drive2d_b2hex_i22.5_scr.json, open_drive2d_b2hex_i25_scr.json, open_drive2d_b2hex_i28_scr.json, open_drive2d_b15hex_i2_scr.json, open_drive2d_b15hex_i4_scr.json, open_drive2d_b15hex_i20_scr.json, open_drive2d_b15hex_i22.5_scr.json, open_drive2d_b15hex_i25_scr.json, open_drive2d_b15hex_i28_scr.json, open_drive2d_l15hex_i2_scr.json, open_drive2d_l15hex_i4_scr.json, open_drive2d_l15hex_i20_scr.json, open_drive2d_l15hex_i22.5_scr.json, open_drive2d_l15hex_i25_scr.json, open_drive2d_l15hex_i28_scr.json

```
python experiments/open_drive2d.py --tag ddir2_R0.4_e500 --eps 0.2 --vin 0.05 --T 6000.0 --starts 4 --dt 0.2
```
Records: open_drive2d_ddir2_R0.4_e500.json, open_drive2d_ddir2_R0.8_e500.json, open_drive2d_ddir_R0.4_e500.json, open_drive2d_ddir_R0.4_e2000.json, open_drive2d_ddir_R0.8_e500.json, open_drive2d_ddir_R1_e500.json, open_drive2d_ddir_t_seed1_R0.4_e500.json, open_drive2d_ddir_t_seed1_R0.4_e2000.json, open_drive2d_ddir_t_seed1_R0.8_e500.json, open_drive2d_ddir_t_seed2_R0.4_e500.json, open_drive2d_ddir_t_seed2_R0.4_e2000.json, open_drive2d_ddir_t_seed2_R0.8_e500.json, open_drive2d_ddir_t_seed2_R1_e500.json, open_drive2d_dhex_ftshort_s1.json, open_drive2d_dhex_ftsix_s1.json, open_drive2d_dhex_t_s1.json, open_drive2d_dhex_t_s2.json, open_drive2d_dhex_t_s3.json, open_drive2d_dhex_t_s4.json, open_drive2d_dhex_tbig_i15.json, open_drive2d_dhex_tsix_s1.json, open_drive2d_dhex_tsixbig_s1.json, open_drive2d_dscan_ft_i5.json, open_drive2d_dscan_ft_i10.json, open_drive2d_dscan_ft_i15.json, open_drive2d_dscan_ft_i20.json, open_drive2d_dscan_ft_i25.json, open_drive2d_dscan_t_i0.json, open_drive2d_dscan_t_i15.json, open_drive2d_dscan_t_i30.json, open_drive2d_dsixmore_a13_t0.05_s4.json, open_drive2d_dsixmore_a13_t0.05_s5.json, open_drive2d_dsixmore_a13_t0_s1.json, open_drive2d_ohex_ft_s1.json, open_drive2d_ohex_ft_wide_s1.json

```
python experiments/open_drive2d.py --tag hjitL_hex --eps 0.2 --vin 0.05 --T 2000.0 --starts 4 --dt 0.2
```
Records: open_drive2d_hjitL_hex.json, open_drive2d_s20hex_s11_T2000.json, open_drive2d_s20hex_s16_T2000.json

### Placement test (experiments/open_place.py)

Records are `open_place_<tag><out>.json` (the suffix `--out` is part of the file name).

```
python experiments/open_place.py --tag L15bandR_s21 --n 8 --times 10,50,100,200,500,1000 --noise 0.02 --dt 0.2 --which Wbar,W --keep all --core_lam 3.0
```
Records: open_place_L15bandR_s21.json, open_place_L15bandR_s22.json, open_place_L15hex_s21.json, open_place_L15hex_s39.json, open_place_dband_ft_s1_tracks.json, open_place_dhex_t_s1_tracks.json, open_place_dhex_t_s2.json, open_place_dhex_t_s3.json, open_place_dhex_t_s4.json, open_place_dscan_ft_i5.json, open_place_dscan_ft_i10.json, open_place_dscan_ft_i25.json, open_place_hjitL_band.json, open_place_hjitL_hex.json, open_place_rband_a13_t0.1_s1.json, open_place_rband_a13_t0.1_s2.json, open_place_rhex_a13_t0.1_s1.json, open_place_rhex_a13_t0.1_s2.json
The records ending `_tracks` were run with `--out _tracks` and the tags dband_ft_s1 and dhex_t_s1; the other records of the group differ in `--tag`.

```
python experiments/open_place.py --tag dband_ft10_s2 --n 8 --times 10,50,100,200,500,1000 --noise 0.02 --dt 0.2 --which Wbar,W
```
Records: open_place_dband_ft10_s2.json, open_place_dband_ft_s1.json, open_place_dhex_t_s1.json

```
python experiments/open_place.py --tag dhex_t_s1 --n 8 --times 10,50,100,200,500,1000 --noise 0.02 --dt 0.2 --which W --out _core --keep core --core_lam 3.0
```
Records: open_place_dhex_t_s1_core.json

```
python experiments/open_place.py --tag dhex_t_s1 --n 8 --times 10,50,100,200,500,1000 --noise 0.02 --dt 0.2 --which W --out _rim --keep rim --core_lam 3.0
```
Records: open_place_dhex_t_s1_rim.json


## 2. Pushes, firing maps, phase maps, volumes and the ceiling (from the stored arguments)

### Sampling the attractor (experiments/settle_push.py)

The pushed clouds of Figure 2 and Table S4 (100 starts, 600 tau, a push of 0.4 units in a random direction for each start, a state every 5 tau). Each record `push_<tag>_<which>_d0.4.json` stores these arguments; the networks are L15hex_s21 and s31, L15bandR_s21, each with `--which W` (learned) or `--which K` (the coupling of the sheet), and the 20 + 40 networks of Table S4 with `--which W`.

```
python experiments/settle_push.py --tag L15hex_s21 --beta 1.2 --which W --n 100 --T 600.0 --delta 0.4 --every 5.0 --mode random
```

```
python experiments/settle_push.py --tag L15bandR_s21 --beta 0.0 --which W --n 100 --T 600.0 --delta 0.4 --every 5.0 --mode random
```

The default push of the script is 0.8, not 0.4; the seed is the script's default (7101).

### Firing maps (experiments/drive_pushmap_batch.py, drive_hd_batch.py)

The record `pushmapB_<tag>.npz` stores the settings: T = 20000, turn = 0.05, arena = 4, seed = 9001, pushes 0.4, 0.5, 0.6 and 0.8, 16 paths in all. The script's default T is 16,000; the paper's records used 20,000. The same command, with the tag changed, wrote the records of L15hex_s21, s25, s30, s31, s36 and s38 (`data/records/pushmapB/`, in the data deposit).

```
python experiments/drive_pushmap_batch.py --tag L15hex_s21 --T 20000 --deltas 0.4,0.5,0.6,0.8 --seeds 4 --turn 0.05 --arena 4 --seed 9001
```

Head direction (ring learned from bands): the record stores T = 20000, tw = 20, turn/arena as the script's defaults, seed = 9101, angular velocities 0.06, 0.1, 0.15 and 0.2.

```
python experiments/drive_hd_batch.py --tag L15bandR_s21 --sws 0.06,0.1,0.15,0.2 --seeds 4 --tw 20 --T 20000 --seed 9101
```

### Phase maps (experiments/open_maps.py, open_phasemap.py, open_ringmaps.py)

Phase maps (experiments/open_maps.py), one command for each group of records of the same arguments; the record is `open_maps_<tag>_<which>.json`. `open_phasemap.py --tag <tag> --which W` then draws the map from it.

```
python experiments/open_maps.py --tag L15hex_s21 --which W --n 12 --eps 0.3 --hold 2.0 --g 1.1 --dt 0.2 --seed 3001
```
Records: open_maps_L15hex_s21_W.json, open_maps_L15hex_s39_W.json, open_maps_dhex_ftsix_s1_W.json, open_maps_dhex_ftsix_s2_W.json, open_maps_dhex_ftsix_s3_W.json, open_maps_dhex_t_s1_W.json, open_maps_dhex_t_s4_W.json, open_maps_dhex_tsix_s1_W.json, open_maps_dhex_tsix_s2_W.json, open_maps_dscan_ft_i10_W.json, open_maps_dsixmore_a13_t0.05_s4_W.json, open_maps_dsixmore_a13_t0.05_s5_W.json, open_maps_dsixmore_a13_t0.05_s6_W.json, open_maps_dsixmore_a13_t0_s1_W.json, open_maps_ohex_ft_s1_W.json

```
python experiments/open_maps.py --tag ohex_ft_s1 --which Wbar --n 12 --eps 0.3 --hold 2.0 --g 1.1 --dt 0.2 --seed 3001
```
Records: open_maps_ohex_ft_s1_Wbar.json

Phase maps of the rings (experiments/open_ringmaps.py):

```
python experiments/open_ringmaps.py --tag L15bandR_s21 --which W --n 24 --eps 0.3 --hold 2.0 --g 1.1 --dt 0.2 --seed 3001 --inside 1.0
```
Records: open_ringmaps_L15bandR_s21_W.json, open_ringmaps_L15bandR_s22_W.json


### Three-dimensional volumes (experiments/open3d_travel.py)

One command for each record in `data/records/open3d_travel/`, from its stored `args`.

```
python experiments/open3d_travel.py --init bcc --beta 1.2 --g0 1.03 --tilt 0.005 --m 0.0 --taua 50.0 --ramp_from 0.9 --ramp_T 4000.0 --T 8000.0 --every 250 --vel_dt 160.0 --vel_n 6 --noise 0.02 --seed 1 --tag b12_g103_t005_m0_M3 --M_lam 3.0 --R_lam 3.0
```

```
python experiments/open3d_travel.py --init bcc --beta 1.2 --g0 1.03 --tilt 0.0 --m 0.0 --taua 50.0 --ramp_from 0.9 --ramp_T 4000.0 --T 8000.0 --every 250 --vel_dt 10.0 --vel_n 6 --noise 0.02 --seed 1 --tag b12_g103_t00_m0_rest --M_lam 2.0 --R_lam 3.0
```

```
python experiments/open3d_travel.py --init bcc --beta 1.2 --g0 1.03 --tilt 0.01 --m 0.0 --taua 50.0 --ramp_from 0.9 --ramp_T 4000.0 --T 8000.0 --every 250 --vel_dt 100.0 --vel_n 6 --noise 0.02 --seed 1 --tag b12_g103_t01_m0_M3 --M_lam 3.0 --R_lam 3.0
```

```
python experiments/open3d_travel.py --init bcc --beta 1.2 --g0 1.03 --tilt 0.02 --m 0.0 --taua 50.0 --ramp_from 0.9 --ramp_T 4000.0 --T 8000.0 --every 250 --vel_dt 40.0 --vel_n 6 --noise 0.02 --seed 1 --tag b12_g103_t02_m0_M3 --M_lam 3.0 --R_lam 3.0
```

```
python experiments/open3d_travel.py --init bcc --beta 1.2 --g0 1.03 --tilt 0.1 --m 0.0 --taua 50.0 --ramp_from 0.9 --ramp_T 4000.0 --T 8000.0 --every 250 --vel_dt 10.0 --vel_n 6 --noise 0.02 --seed 1 --tag b12_g103_t10_m0 --M_lam 2.0 --R_lam 3.0
```

```
python experiments/open3d_travel.py --init bcc --beta 1.2 --g0 1.05 --tilt 0.005 --m 0.0 --taua 50.0 --ramp_from 0.9 --ramp_T 4000.0 --T 8000.0 --every 250 --vel_dt 160.0 --vel_n 6 --noise 0.02 --seed 1 --tag b12_g105_t005_m0_M3 --M_lam 3.0 --R_lam 3.0
```

```
python experiments/open3d_travel.py --init bcc --beta 1.2 --g0 1.05 --tilt 0.0 --m 0.0 --taua 50.0 --ramp_from 0.9 --ramp_T 4000.0 --T 8000.0 --every 250 --vel_dt 10.0 --vel_n 6 --noise 0.02 --seed 1 --tag b12_g105_t00_m0_rest --M_lam 2.0 --R_lam 3.0
```

```
python experiments/open3d_travel.py --init bcc --beta 1.2 --g0 1.05 --tilt 0.01 --m 0.0 --taua 50.0 --ramp_from 0.9 --ramp_T 4000.0 --T 8000.0 --every 250 --vel_dt 100.0 --vel_n 6 --noise 0.02 --seed 1 --tag b12_g105_t01_m0_M3 --M_lam 3.0 --R_lam 3.0
```

```
python experiments/open3d_travel.py --init bcc --beta 1.2 --g0 1.05 --tilt 0.02 --m 0.0 --taua 50.0 --ramp_from 0.9 --ramp_T 4000.0 --T 8000.0 --every 250 --vel_dt 40.0 --vel_n 6 --noise 0.02 --seed 1 --tag b12_g105_t02_m0 --M_lam 2.0 --R_lam 3.0
```

```
python experiments/open3d_travel.py --init bcc --beta 1.2 --g0 1.05 --tilt 0.05 --m 0.0 --taua 50.0 --ramp_from 0.9 --ramp_T 4000.0 --T 8000.0 --every 250 --vel_dt 10.0 --vel_n 6 --noise 0.02 --seed 1 --tag b12_g105_t05_m0 --M_lam 2.0 --R_lam 3.0
```

```
python experiments/open3d_travel.py --init bcc --beta 1.2 --g0 1.05 --tilt 0.05 --m 0.5 --taua 50.0 --ramp_from 0.9 --ramp_T 4000.0 --T 8000.0 --every 250 --vel_dt 10.0 --vel_n 6 --noise 0.02 --seed 1 --tag b12_g105_t05_m05 --M_lam 2.0 --R_lam 3.0
```

```
python experiments/open3d_travel.py --init bcc --beta 1.2 --g0 1.05 --tilt 0.05 --m 0.0 --taua 50.0 --ramp_from 0.9 --ramp_T 4000.0 --T 8000.0 --every 250 --vel_dt 10.0 --vel_n 6 --noise 0.02 --seed 1 --tag b12_g105_t05_m0_M3 --M_lam 3.0 --R_lam 3.0
```

```
python experiments/open3d_travel.py --init bcc --beta 1.2 --g0 1.05 --tilt 0.05 --m 2.0 --taua 50.0 --ramp_from 0.9 --ramp_T 4000.0 --T 8000.0 --every 250 --vel_dt 10.0 --vel_n 6 --noise 0.02 --seed 1 --tag b12_g105_t05_m2 --M_lam 2.0 --R_lam 3.0
```

```
python experiments/open3d_travel.py --init bcc --beta 1.2 --g0 1.05 --tilt 0.1 --m 0.0 --taua 50.0 --ramp_from 0.9 --ramp_T 4000.0 --T 8000.0 --every 250 --vel_dt 10.0 --vel_n 6 --noise 0.02 --seed 1 --tag b12_g105_t10_m0 --M_lam 2.0 --R_lam 3.0
```

```
python experiments/open3d_travel.py --init bcc --beta 1.2 --g0 1.1 --tilt 0.0 --m 0.0 --taua 50.0 --ramp_from 0.9 --ramp_T 4000.0 --T 8000.0 --every 250 --vel_dt 10.0 --vel_n 6 --noise 0.02 --seed 1 --tag b12_g110_t00_m0_rest --M_lam 2.0 --R_lam 3.0
```

```
python experiments/open3d_travel.py --init bcc --beta 1.2 --g0 1.1 --tilt 0.05 --m 0.0 --taua 50.0 --ramp_from 0.9 --ramp_T 4000.0 --T 8000.0 --every 250 --vel_dt 10.0 --vel_n 6 --noise 0.02 --seed 1 --tag b12_g110_t05_m0 --M_lam 2.0 --R_lam 3.0
```

```
python experiments/open3d_travel.py --init bcc --beta 1.2 --g0 1.1 --tilt 0.1 --m 0.0 --taua 50.0 --ramp_from 0.9 --ramp_T 4000.0 --T 8000.0 --every 250 --vel_dt 10.0 --vel_n 6 --noise 0.02 --seed 1 --tag b12_g110_t10_m0 --M_lam 2.0 --R_lam 3.0
```

```
python experiments/open3d_travel.py --init bcc --beta 1.2 --g0 1.1 --tilt 0.1 --m 0.0 --taua 50.0 --ramp_from 0.9 --ramp_T 4000.0 --T 8000.0 --every 250 --vel_dt 10.0 --vel_n 6 --noise 0.02 --seed 1 --tag b12_g110_t10_m0_M3 --M_lam 3.0 --R_lam 3.0
```

```
python experiments/open3d_travel.py --init bcc --beta 2.0 --g0 1.05 --tilt 0.05 --m 0.0 --taua 50.0 --ramp_from 0.9 --ramp_T 4000.0 --T 8000.0 --every 250 --vel_dt 10.0 --vel_n 6 --noise 0.02 --seed 1 --tag b20_g105_t05_m0 --M_lam 2.0 --R_lam 3.0
```

```
python experiments/open3d_travel.py --init bcc --beta 1.2 --g0 1.05 --tilt 0.02 --m 0.0 --taua 50.0 --ramp_from 0.9 --ramp_T 4000.0 --T 8000.0 --every 250 --vel_dt 50.0 --vel_n 6 --noise 0.02 --seed 1 --tag big_b12_g105_t02_M3 --M_lam 3.0 --R_lam 5.0
```

```
python experiments/open3d_travel.py --init bcc --beta 1.2 --g0 1.05 --tilt 0.05 --m 0.0 --taua 50.0 --ramp_from 0.9 --ramp_T 4000.0 --T 4000.0 --every 250 --vel_dt 20.0 --vel_n 6 --noise 0.02 --seed 1 --tag big_b12_g105_t05_M3 --M_lam 3.0 --R_lam 5.0
```

```
python experiments/open3d_travel.py --init ramp --beta 1.2 --g0 1.1 --tilt 0.02 --m 0.0 --taua 50.0 --ramp_from 0.9 --ramp_to 1.05 --ramp_T 4000.0 --T 8000.0 --every 250 --vel_dt 40.0 --vel_n 6 --noise 0.02 --seed 1 --tag ramp_b12_t02_m0_M3 --M_lam 3.0 --R_lam 3.0
```

```
python experiments/open3d_travel.py --init ramp --beta 1.2 --g0 1.1 --tilt 0.05 --m 0.0 --taua 50.0 --ramp_from 0.9 --ramp_to 1.05 --ramp_T 4000.0 --T 8000.0 --every 250 --vel_dt 10.0 --vel_n 6 --noise 0.02 --seed 1 --tag ramp_b12_t05_m0 --M_lam 2.0 --R_lam 3.0
```

```
python experiments/open3d_travel.py --init ramp --beta 2.0 --g0 1.1 --tilt 0.05 --m 0.0 --taua 50.0 --ramp_from 0.9 --ramp_to 1.05 --ramp_T 4000.0 --T 8000.0 --every 250 --vel_dt 10.0 --vel_n 6 --noise 0.02 --seed 1 --tag ramp_b20_t05_m0 --M_lam 2.0 --R_lam 3.0
```

### Three-dimensional volumes with the bias along a lattice axis (experiments/open3d_travel_axis.py)

```
python experiments/open3d_travel_axis.py 100 --init bcc --beta 1.2 --g0 1.05 --tilt 0.05 --m 0.0 --taua 50.0 --ramp_from 0.9 --ramp_T 4000.0 --T 8000.0 --every 250 --vel_dt 20.0 --vel_n 6 --noise 0.02 --seed 1 --tag axis100_b12_g105_t05_M3 --M_lam 3.0 --R_lam 3.0
```
Record: open3d_travel/open3d_travel_axis100_b12_g105_t05_M3.json

```
python experiments/open3d_travel_axis.py 111 --init bcc --beta 1.2 --g0 1.05 --tilt 0.05 --m 0.0 --taua 50.0 --ramp_from 0.9 --ramp_T 4000.0 --T 8000.0 --every 250 --vel_dt 20.0 --vel_n 6 --noise 0.02 --seed 1 --tag axis111_b12_g105_t05_M3 --M_lam 3.0 --R_lam 3.0
```
Record: open3d_travel/open3d_travel_axis111_b12_g105_t05_M3.json


### The 240-run ceiling (experiments/open_basin.py)

```
python experiments/open_basin.py --gains 1.02,1.1,1.2,1.4,1.6 --betas 0,0.3,0.6,1.2 --T 1500.0
python analysis/basin_morph.py
python analysis/pattern_complexity_local.py
```


## Pattern map, ramps and checks (environment-driven; the records do not store the command)

`open_map_gpu.py` takes the sheet from environment variables, which no record stores. The values below are those of the Methods (pattern
map and onset ramp on the smooth-edged disc, 200 x 200 interior). `ramp_panel.py`, `ramp_rates.py` and `ramp_snaps.py` (Figure 3C) use the
disc with a raised-cosine margin of 20, fixed in the code, and need no environment variable.

```
SHEET_GEOM=disc SHEET_SHAPE=smooth SHEET_M=60 OUT_SUFFIX=_disc python experiments/open_map_gpu.py map      # open_map_gpu_map_disc.json
SHEET_GEOM=disc SHEET_SHAPE=smooth SHEET_M=60 OUT_SUFFIX=_disc python experiments/open_map_gpu.py ramp     # open_map_gpu_ramp_disc.json
python experiments/open_map_gpu.py map                                                                    # open_map_gpu_map.json (square sheet, 20-unit taper)
python experiments/open_map_recipe.py <tag> <betas> [<gains>]                                              # Figure 1B and 1D: weak adaptation m 0.5, bias 0.1 at 13 degrees (extended map: see below)
python experiments/ramp_panel.py                                                                           # ramp_panel.json (Figure 3C; disc, raised-cosine margin of 20)
python experiments/ramp_rates.py                                                                           # ramp_rates.json (disc, raised-cosine margin of 20)
python experiments/ramp_snaps.py                                                                           # ramp_snaps.npz (Figure 3C, right)
python experiments/open_patterns.py spacing                                                                # open_patterns_spacing.json (Figure 1C)
python experiments/measure_wavelengths.py                                                                  # measure_wavelengths.json
RECIPE=1 python experiments/open_map_sigmoid.py recipe 0.5,0.4,0.3,0.2,0.1                                 # open_map_sigmoid_recipe.json, the sigmoid control of Figure S1 (adaptation and bias)
python experiments/open_map_sigmoid.py <tag> 0.5,0.4,0.3,0.2,0.1                                           # the same without adaptation or bias
python experiments/check_input_range.py [--recipe]                                                         # check_input_range[_recipe].json
python experiments/check_turnover_map.py                                                                   # check_turnover_map.json
```

The stored records show the conditions of the pattern maps. `open_map_recipe_ext.json` holds 35 entries, one for each of the loop gains
g0 of 0.9, 0.98, 1.8, 2, 2.5, 3 and 4 at each of the betas 0, 0.15, 0.3, 0.6 and 1.2, run on seeds 1 to 10 for 1,000 tau with m 0.5, bias
0.1 and angle 13 (the Methods, Pattern formation without plasticity). The command is

```
python experiments/open_map_recipe.py ext 0,0.15,0.3,0.6,1.2 0.9,0.98,1.8,2,2.5,3,4
```

The gains 1.02 to 1.6 of the same map are in `open_map_recipe_allseeds.npz` (the final state of every seed), which also holds 0.98 and 3 for
betas 0 and 1.2. No script in this folder writes that file; its command line was not saved. The arguments above and the script's default
gains reproduce the conditions, not necessarily the file names.

## Controls on the sheet

Commands that wrote the stored records (the arguments are those of the records):

```
python experiments/open_rotation_probe.py --T 20000.0 --geom disc --shape smooth --M 60 --six 0.0 --tilt 0.05 --m 2.0 --angles 0,5,10,15,20,25 --tag disc
```
Record: open_rotation_probe_disc.json

```
python experiments/open_rotation_probe.py --T 20000.0 --geom disc --shape smooth --M 60 --six 0.0 --aniso 0.05 --anchor_angle 0.0 --tilt 0.05 --m 2.0 --angles 0,5,10,15,20,25 --tag disc_ell05
```
Record: open_rotation_probe_disc_ell05.json

```
python experiments/open_rotation_probe.py --T 20000.0 --geom disc --shape smooth --M 60 --six 0.1 --aniso 0.0 --anchor_angle 0.0 --tilt 0.05 --m 2.0 --angles 0,5,10,15,20,25 --tag disc_six01
```
Record: open_rotation_probe_disc_six01.json

```
python experiments/open_rotation_probe.py --T 20000.0 --geom disc --shape smooth --M 60 --six 0.2 --aniso 0.0 --anchor_angle 0.0 --tilt 0.05 --m 2.0 --angles 0,5,10,15,20,25 --tag disc_six02
```
Record: open_rotation_probe_disc_six02.json

```
python experiments/open_rotation_probe.py --T 20000.0 --geom disc --shape smooth --M 60 --six 0.0 --aniso 0.0 --anchor_angle 0.0 --tilt 0.1 --m 2.0 --angles 0,5,10,15,20,25 --tag rotm2t0.1
```
Record: open_rotation_probe_rotm2t0.1.json

```
python experiments/open_rotation_probe.py --T 20000.0 --geom disc --shape smooth --M 60 --six 0.0 --aniso 0.0 --anchor_angle 0.0 --tilt 0.2 --m 2.0 --angles 0,5,10,15,20,25 --tag rotm2t0.2
```
Record: open_rotation_probe_rotm2t0.2.json

```
python experiments/open_static_test.py --tag dstatic --K 1,2,3,5 --n 100
```
Record: open_static_test_dstatic.json

```
python experiments/open_static_test.py --tag dstatic --K 1,2,3,5 --n 100 --out _v2
```
Record: open_static_test_dstatic_v2.json

```
python experiments/open_recipe_probe.py --m 0.5 --tilts 0.05,0.1,0.2 --angle 13.0 --T 20000.0 --taua 50.0 --tag m0.5
```
Record: open_recipe_probe_m0.5.json

```
python experiments/open_band_speed.py --ms 0,0.5,1,2 --tilts 0.05,0.1 --angle 13.0 --T_settle 3000.0 --T_meas 3000.0 --taua 50.0
```
Record: open_band_speed.json

Records and commands from the scripts' docstrings (the record stores no arguments, or the command line was not saved):

```
python experiments/open_map_gpu.py hyst   # square sheet; on the smooth-edged disc: SHEET_GEOM=disc SHEET_SHAPE=smooth SHEET_M=60 OUT_SUFFIX=_disc python experiments/open_map_gpu.py hyst   (open_map_gpu_hyst_disc.json)
python experiments/open_shift_sweep.py --tag L15hex_s21 --deltas 0.05,0.1,0.2,0.4,0.8,1.6        # also L15bandR_s21 and dband_ft_s1; the number of starts (--n, default 16) is not stored
python experiments/open_edge_drag.py square:cos:20 disc:cos:20 square:cos:60 square:smooth:60 disc:cos:60 disc:smooth:60 square:smooth:100 disc:smooth:100
KERNEL=ohex_ft_s1 python experiments/open_edge_drag.py square:cos:20 square:smooth:60 disc:smooth:60 disc:smooth:100          # open_edge_drag.json holds both
python experiments/open_standing.py square:cos:20 disc:smooth:60                                   # open_standing.json (three seeds of each edge)
python experiments/open_bands_time.py                                                              # open_bands_time.json (square sheet)
SHEET_GEOM=disc SHEET_SHAPE=smooth SHEET_M=60 OUT_SUFFIX=_disc python experiments/open_bands_time.py   # open_bands_time_disc.json
python experiments/open_imprint_scan.py --tag ohex_ft_s1     # reads the learned weights of that run; variants are stored in the record
python experiments/diag_run.py <tag> [<tag> ...]             # diagnostics/diag_<tag>.json
python experiments/band_alignment.py <tag> [<tag> ...]       # band_alignment.json
python experiments/check_input_range.py [--recipe]           # check_input_range[_recipe].json
python experiments/check_turnover_map.py                     # check_turnover_map.json
python experiments/open3d_basin.py --gains 1.05,1.1,1.2 --betas 0,0.6,1.2 --T 1500.0 --si 2.5   # reads no weights; writes open3d_basin.json
```

`open_rotation_probe.py` draws its initial noise before it seeds the generator (see KNOWN_ISSUES.md).

The push speeds of the paper come from `analysis/push_remeasure.py`. Its records (`data/records/push_remeasure/`, one for each command; `<cache>` is OPEN_CACHE, `<outdir>` any folder) were written by

```
python analysis/push_remeasure.py <cache>/open_L15bandR_s24.pt 0 300 <outdir> W
python analysis/push_remeasure.py <cache>/open_L15bandR_s24.pt 0.05,0.02 300,300 <outdir>
python analysis/push_remeasure.py <cache>/open_L15bandR_s25.pt 0.05 300 <outdir>
python analysis/push_remeasure.py <cache>/open_L15hex_s33.pt 0 300 <outdir> W
python analysis/push_remeasure.py <cache>/open_L15hex_s33.pt 0.05 300 <outdir>
python analysis/push_remeasure.py <cache>/open_L15hex_s33.pt 0.1,0.2 300,300 <outdir>
python analysis/push_remeasure.py <cache>/open_L15hex_s39.pt 0 300 <outdir> W
python analysis/push_remeasure.py <cache>/open_L15hex_s39.pt 0.05,0.02 300,300 <outdir>
python analysis/push_remeasure.py <cache>/open_L15hex_s40.pt 0.05,0.1 300,300 <outdir>
```

The records were written by an earlier copy of the script, which stored the older whitened measure as `v_paper`; the copy in this folder stores zeros there. The learned weights are not in this folder.


## Analysis commands

```
python analysis/s20_analysis.py --prefix s20                                             # s20_analysis.json
python analysis/s20_analysis.py --prefix L15                                              # L15_analysis.json (the confirmatory set, seeds 21 to 40 by default; see data/criteria/)
python analysis/basin_morph.py                                                            # basin_morph.json
python analysis/pattern_complexity_local.py                                               # pattern_complexity_local.json
python analysis/pattern_complexity_shuffle.py
python analysis/topo_rescore.py --out topo.jsonl --m 600 --shuffles 20 <push clouds .npz>  # Table S4, standard setting
python analysis/table_s4/sweep_dir.py --out sweep.jsonl <push clouds .npz>                 # Table S4, varied settings
python analysis/table_s4/mobility_all.py <folder of push clouds>                           # two-axis mobility
python analysis/travel_winding.py <prefix> <first seed> <last seed> [<tau_w>]            # smallest winding of the learned lattices (travel_winding_*.json)
python analysis/table_s4/mobility_dir.py <push clouds .npz> ... > mobility_new.txt          # two-axis mobility of named clouds
python analysis/analyse_pushmapB.py pushmapB_L15hex_s21.npz [...] > pushmapB_summary.jsonl  # firing-map summaries
python analysis/validate_topology_open.py [--draws 10]                                     # validation of the topology read-out; more than 10 minutes, and PYTHONHASHSEED changes the draws
python analysis/push_remeasure.py <cache>/open_L15hex_s33.pt 0.05 300 <outdir>             # the push speeds of the paper (below)
python analysis/table_s4/make_tableS4_extended.py --old <inputs> --new <results>
# python analysis/table_s4/compile_tableS4.py   (tableS4_topology_all.csv; cannot be run from this folder: it stops because the topology files of 15 band networks are not deposited)
python analysis/fb_travel_xcorr.py <snaps folder> <records folder> <out.json> <tag> [<tag> ...]
python analysis/heys_forward.py ; python analysis/gu_forward.py ; python analysis/gu_module2_fit.py
AS_G_FIT=0.18 AS_LAMBDAS=210 AS_TAG=_v2 AS_PANEL_LETTER="" python analysis/angular_structure.py   # angular_structure_v2.json (Figure S9C)
python analysis/micromap_model.py                                                         # needs micromap.json
python analysis/rivals/r1_fits.py ; python analysis/rivals/r3_anatomy.py
python analysis/rivals/t2_pools.py <heys|gu1|gu2> 1000 none,gauss,damped,periodic ; python analysis/rivals/t2_pools_dog.py <heys|gu1|gu2> 1000     # the pools; N = 1,000 in the paper
python analysis/rivals/r2_boot_dog.py ; python analysis/rivals/r2_combined.py ; python analysis/rivals/r2_shared.py
<second environment>/bin/python analysis/fig2_analysis.py <push cloud .npz> ...             # the second environment (requirements-umap.txt); writes fig2an_* and umap_sub1500_*
```

The topology commands (`topo_rescore.py`, `sweep_dir.py`) read the pushed clouds of the 60 networks (about 2.4 GB), which are not in
this folder. `analysis/digitise/` reads values off the published figures and needs the publishers' PDFs (set `ARTICLES_DIR`).

## Figures and tables

```
python figures/fig1.py ; python figures/fig2.py ; python figures/fig3.py ; python figures/fig4.py
python figures/tables_S1_S4.py                                   # Tables S1 and S4 (openpyxl)
python figures/figS02_sampling.py ; python figures/figS03_criteria.py ; python figures/figS04_direction_tuning.py
python figures/figS05a_stability.py
LETTER_MAP="A=E,B=F,C=G" python figures/figS05b_pinning.py              # Figure S5, page 2
python figures/figS06a_adaptation.py ; python figures/figS06d_feedback.py
LETTER_MAP="A=J,B=K,C=L,D=M" python figures/figS06c_direction.py        # Figure S6, page 3
LETTER_MAP="A=E,B=F,C=G,D=H,E=I" python figures/figS06b_edge.py        # Figure S6, page 2
python figures/figS07b_irregular.py                                  # Figure S7 (rows 0 to 575 of its output are the page of the supplement)
python figures/figS08a_ceiling.py
LETTER_MAP="D=E" python figures/fig3_design.py D1                     # Figure S8E
LETTER_MAP="A=F,B=G,C=H,D=I,E=J,F=K,G=L" SAVE_AS=cmpS7_c python figures/figS08c_two_scale.py   # Figure S8F to S8L
python figures/figS09a_gu_heys.py ; python figures/figS09b_angular.py ; python figures/figS09c_forward_rivals.py
```

Figures are written to `out/` as PNG and PDF with a `.log` that names every number drawn and its source file. The scripts keep the
stems of their older names (`figS8_v2.png` for Figure S1 and so on); KNOWN_ISSUES.md gives the output name of each script and which pages of the supplement it redraws exactly. The pages of the supplement were assembled from the panel images by hand.
`LETTER_MAP` relabels the panel letters (see `figures/figstyle.py`).

## The plain Hebbian control

```
python experiments/open_learn_hebb.py ...      # as open_learn.py, with --rule hebb_sub or hebb_div (model/hebb_rules.py)
python experiments/open_test_long.py ...       # as open_test.py, for the control's networks (longer settling)
```
The learning commands of the full-size subtractive control (L15hexHS, L15bandRHS) are in section 1, with `open_learn_hebb.py`. The cut-down control with all three rules (cov, hebb_sub, hebb_div) on a 120-unit square sheet, and its tests, are

```
python experiments/open_learn_hebb.py --L 120 --M 20 --T 8000 --tauw 3000 --ck 2000 --seed 1 --m 0.5 --tilt 0.1 --angle 13 --beta 1.2 --rule hebb_div --tag Q2_hex_hebb_div
python experiments/open_test.py --tag Q2_hex_hebb_div --beta 1.2 --starts 60 --drag 8
python experiments/open_test_long.py --tag Q2_hex_hebb_div --beta 1.2 --starts 60 --drag 8 --settle 800
```

for each of `--rule cov`, `hebb_sub` and `hebb_div` (tags `Q2_<band|hex>_<cov|hebb_sub|hebb_div>`) and for bands with `--beta 0.0`. The records are in `data/records/hebb_norm/quick2/` and `quick2_long/`; the tests of all of them are listed in section 1.

## Commands that are not listed

- The scripts that wrote `open_map_recipe_allseeds.npz`, `fig1_recipe_snap.json`, `micromap.json`, `fig3_AB.png`, `t2_fits.json` and the lane
  records of the sheets with cells of different response asymmetry (`hetbeta/`) are not in this folder, and neither are their command lines.
- The scripts that made `picks_*.json` from the rest test of the two-length-scale coupling and that wrote its `travel.json` summaries are not
  in this folder; the picks themselves are in `data/records/two_scale/`.
- `analysis/digitise/` needs the publishers' PDFs (set `ARTICLES_DIR`); no record stores its command beyond the docstring of each script.
- The pushed clouds, the topology files of 15 band networks and the learned weights are not in this folder, so the commands that read them
  (sections 1 and 2, and the Table S4 chain) cannot be run here.
