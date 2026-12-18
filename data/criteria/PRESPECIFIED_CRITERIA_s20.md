# Pre-specified criteria for the 20-seed one-recipe runs (written 13 Oct 2026, ~20:45 BST, before any s20 test result was read)

Recipe: weak fatigue m 0.5 (tau_a 50 tau, J_a 0.01, g = 1.11), bias 0.1 units at 13 deg, smooth-edged disc (L 200, M 60), from noise,
tau_w 10,000 tau, 30,000 tau, seeds 1 to 20 for bands (beta 0) and for honeycombs (beta 1.2). Tests: open_test.py (400 settled starts,
drag, push) for all 40; open_drive2d.py (moving honeycomb input, 6,000 tau, 4 starts) for the 20 honeycombs. Learning q at 30,000 tau
is a description, not a criterion.

Honeycomb networks, outcome classes (decided from the drive test, W = learned connectivity):
- TORUS: weaker of the two tracking gains (median over starts) >= 0.9, AND the driven states cover at least 80% of the phase bins that the
  input's own phase path covers in the same 6,000 tau (12 x 12 bins).
- RING OF HONEYCOMBS: weaker tracking gain < 0.5 (the state follows the input along one circle only).
- INTERMEDIATE: anything else.
Reported: counts of each class with Wilson 95% intervals; per-seed weaker tracking gain, coverage relative to the input, q.
The q-tracking threshold read off the earlier seven networks (q <= 0.006 tracks, >= 0.0065 slips) is tested as a prediction on these 20:
agreement counted per seed (TORUS predicted iff q <= 0.006).

Band networks, outcome classes (decided from open_test, W):
- RING: drag tracking gain (median) >= 0.85 AND relative occupancy of the 24 phase bins by the 400 settled states >= 0.8.
- PINNED: drag tracking gain < 0.5 or relative occupancy < 0.3.
- INTERMEDIATE: anything else.

Within-seed comparison of W with its translation average W_bar: Wilcoxon signed-rank on drag tracking gain (bands) and on the weaker
drive tracking gain (honeycombs), with a bootstrap 95% interval on the median difference.

Topology readings at rest are NOT used as criteria (clustered clouds can read as a ring; Opus Methods critique D2, 13 Oct).
Topology under drive is reported only beside the topology of the input's own phase path (D1).
