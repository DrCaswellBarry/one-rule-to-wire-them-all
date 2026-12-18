# Pre-specified criteria for the confirmatory 20-seed runs with longer learning (written 17 Oct 2026, 16:25 BST, before any run started)

Recipe: weak fatigue m 0.5 (tau_a 50 tau, J_a 0.01, g = 1.11), bias 0.1 units at 13 deg, smooth-edged disc (L 200, M 60), from noise,
tau_w 15,000 tau, 60,000 tau (the s20 set used tau_w 10,000 and 30,000 tau). Fresh seeds 21 to 40 for bands (beta 0) and for honeycombs
(beta 1.2), batched five at a time. Tests as for the s20 set: open_test.py (400 settled starts, drag, push) for all 40; open_drive2d.py
(moving honeycomb input 7 deg from k1, 0.05 units per tau, 6,000 tau, 4 starts) for the 20 honeycombs. Learning q is a description,
not a criterion.

The classes and thresholds are those of PRESPECIFIED_CRITERIA_s20.md, unchanged:
- Honeycomb networks: TORUS if the weaker tracking gain (median over starts) >= 0.9 and the driven states' coverage of 12 x 12 phase bins
  (first start) is at least 0.8 of the input's own coverage (ratio of the two fractions, as implemented in s20_analysis.py); RING OF
  HONEYCOMBS if the weaker tracking gain < 0.5; otherwise INTERMEDIATE. The overlap reading (share of the input's own bins that the driven
  state also visited, >= 0.8) is reported beside it for every network.
- Band networks: RING if drag tracking gain (median) >= 0.85 and relative occupancy of 24 phase bins by 400 settled states >= 0.8; PINNED if
  gain < 0.5 or occupancy < 0.3; otherwise INTERMEDIATE.
Reported: counts with Wilson 95% intervals; W against W_bar by Wilcoxon signed-rank with a bootstrap 95% interval on the median difference;
q <= 0.006 tested as a predictor of a torus (agreement in both directions). Topology at rest is not a criterion.
Motivation (screens, FINAL_NUMBERS 20q to 20s): with tau_w 15,000 and 60,000 tau, the band seed numbers that failed in the s20 set (1, 2,
6, 8, 12) all met the ring criteria, and honeycombs set at 2, 4, 20, 22.5, and 25 deg tracked (weaker gain 0.97 to 1.00); one set at 28 deg
(2 deg from a row of bumps) wired a ring of honeycombs.
