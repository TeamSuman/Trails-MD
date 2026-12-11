| landscape | bad CV | bad-CV WTMetaD found (best of sweep) | true-CV WTMetaD found | K | KM steps to K: bad / true | WTMetaD struggles? | best low-knowledge arm | arm wins? | overall win |
|---|---|---|---|---|---|---|---|---|---|
| `muller_brown_hot` | partial | 3 | 3 | 3 | 1.87e+04 / 2.3e+04 | no | `trailsmd_density_gen` (3 found, KM 5.46e+04, P(faster) 0.00, extra basins -) | no | no |
| `muller_brown_hot` | rotated | 3 | 3 | 3 | 1.65e+04 / 2.3e+04 | no | `trailsmd_density_gen` (3 found, KM 5.46e+04, P(faster) 0.00, extra basins -) | no | no |
| `muller_brown_hot` | pca_start | 3 | 3 | 3 | 3.38e+04 / 2.3e+04 | no | `trailsmd_density_gen` (3 found, KM 5.46e+04, P(faster) 0.00, extra basins -) | no | no |
| `hidden_barrier_mb` | partial | 6 | 6 | 6 | 3.26e+06 / 1.95e+05 | YES | `trailsmd_density_gen` (6 found, KM 5.11e+05, P(faster) 1.00, extra basins -) | YES | **WIN** |
| `hidden_barrier_mb` | pca_start | 6 | 6 | 6 | 1.14e+06 / 1.95e+05 | YES | `trailsmd_density_gen` (6 found, KM 5.11e+05, P(faster) 0.67, extra basins -) | YES | **WIN (marginal)** |
| `mechanism_switch` | partial | 3 | 3 | 3 | 1.79e+06 / 3.9e+05 | YES | `trailsmd_density_gen` (3 found, KM 2.26e+06, P(faster) 0.33, extra basins -) | no | no |
| `mechanism_switch` | pca_start | 1 | 3 | 3 | inf / 3.9e+05 | YES | `trailsmd_density_gen` (3 found, KM n/a (K=1), P(faster) n/a, extra basins [2]) | YES | **WIN** |
| `many_basin` | pca_start | 19 | 20 | 20 | inf / 5.99e+05 | YES (marginal) | `trailsmd_density_gen` (21 found, KM 3e+05, P(faster) 1.00, extra basins -) | YES | **WIN (marginal)** |
| `embedded_switches` | pca_start | 8 | 31 | 31 | inf / 1.49e+06 | YES | `fps_gen` (8 found, KM 1.28e+06, P(faster) 0.33, extra basins -) | no | no |
| `decoy_trap` | partial | 2 | 4 | 4 | inf / 1.89e+04 | YES (marginal) | `least_counts_gen` (4 found, KM 2.56e+04, P(faster) 0.00, extra basins -) | YES | **WIN (marginal)** |
