| gate | criterion (spec section 6) | measured | verdict | evidence |
|---|---|---|---|---|
| A1 | FV lambda within 15% of exact Dirichlet lambda1 (DW, two Omega); Del Moral vs kill estimators within 5% | unit test (tests/atlas); no result JSON | PASS (commit 99a8a99) | git log 99a8a99 |
| A2 | committed k on DW h=5 within 30% of exact basin_rates | unit test; no result JSON | PASS (commit e52ed76) | git log e52ed76 |
| B | muller_brown_hot, 3 seeds @6e7: all basins, |log10 err| <= 0.15, coverage >= 0.7, certified, invariance | found [3, 3, 3]/3; err median 0.020 (max 0.072); coverage 1.00; certified 3/3; c_omega invariance PASS (min 0.83) | PASS | fv_gateB_6e7, fv_invariance_quick |
| C | hidden_barrier_mb flagged in >= 70% seeds, control <= 10% | nonstationary flag, hidden_barrier_mb: obs 0/5, true 1/5; control: obs 0/5, true 0/5 | FAIL (hidden-coordinate claim dropped) | fv_full |
| E | false-cert <= 10% pooled; median log10(p_claim/p_true) >= 0 | 0/50 false certs; 10 runs certified, all on ['muller_brown_hot']; median log10 ratio (p_true > 1e-9, n=19) +0.05; obs only (n=9) -0.94 | PASS formally; evidence weak (one landscape; obs variant not conservative) | fv_full, wtmetad_fv |
| D | OpenMM FV rate within 2 sigma of toy, D within 5% | parity tests in 8ae9af2 only; no FV-on-OpenMM benchmark in results/ | not benchmarked (tests only) | git log 8ae9af2 |
