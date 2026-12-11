| landscape | latent dim | obs / true-CV dim | basins (labels) | kT | exact start-basin mean residence (steps) | what it stresses |
|---|---|---|---|---|---|---|
| `double_well_1d_h6` | 1 | 1 / 1 | 2 | 1 | 1.60e+05 | 1-D rate sanity, barrier 6 kT |
| `muller_brown` | 2 | 2 / 2 | 3 | 1 | 1.23e+07 | classic 2-D, A->C 10.6 kT, C->B 0.9 kT |
| `muller_brown_hot` | 2 | 2 / 2 | 3 | 1.5 | 5.64e+05 | MB at kT=1.5; rates reachable by plain MD |
| `wolfe_quapp` | 2 | 2 / 2 | 3 | 0.55 | - | 2-D, asymmetric |
| `hidden_barrier_mb` | 3 | 2 / 3 | 6 | 1 | 2.43e+06 | slow hidden z (8 kT) gates MB saddle; observe sees (x,y) only |
| `hidden_barrier_mb_control` | 3 | 2 / 3 | 3 | 1 | 1.22e+07 | same, z irrelevant (false-positive control) |
| `mechanism_switch` | 4 | 4 / 4 | 3 | 1 | 2.91e+07 | sequential, multiplicatively coupled barriers (4-D) |
| `golf_course_6` | 6 | 6 / 6 | 4 | 1 | - | flat 6-D plateau, 4 tiny deep wells (entropic) |
| `golf_course_10` | 10 | 10 / 10 | 4 | 1 | - | same in 10-D |
| `entropic_maze` | 2 | 2 / 2 | 4 | 1 | - | corridors, entropic bottleneck |
| `many_basin` | 5 | 5 / 5 | 21 | 1 | - | 5-D, 21 minima, 3 bumps; certification must fail |
| `curved_valley` | 2 | 2 / 2 | 2 | 1 | - | banana valley |
| `anisotropic_mb` | 2 | 2 / 2 | 3 | 1 | - | MB with position-dependent anisotropic D(x) |
| `embedded_switches` | 15 | 300 / 5 | 32 | 1 | 6.44e+04 | 5 switches in 15-D latent, 300 observed features, 32 basins |
