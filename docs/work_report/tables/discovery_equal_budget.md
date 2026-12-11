| landscape | method | source dir | seeds | budget | runs that found ALL basins | KM median first visit of last basin | per-seed step of last first-visit (sorted; never = not found) |
|---|---|---|---|---|---|---|---|
| `double_well_1d_h6` | `trailsmd_density_obs` | density_check | 5 | 1e+07 | 5 / 5 | 20480 | 15360, 20480, 20480, 25600, 30720 |
| `double_well_1d_h6` | `trailsmd_density_true` | density_check | 5 | 1e+07 | 5 / 5 | 20480 | 20480, 20480, 20480, 25600, 35840 |
| `double_well_1d_h6` | `wtmetad_true_cvs_fair` | density_check | 5 | 3e+05 | 5 / 5 | 6144 | 6144, 6144, 6144, 7168, 8704 |
| `double_well_1d_h6` | `least_counts` | density_check | 5 | 1e+07 | 5 / 5 | 25600 | 20480, 25600, 25600, 25600, 30720 |
| `double_well_1d_h6` | `fps` | density_check | 5 | 1e+07 | 5 / 5 | 35840 | 25600, 30720, 35840, 46080, 61440 |
| `double_well_1d_h6` | `plain_md` | density_check | 5 | 1e+07 | 5 / 5 | 2.61e+05 | 92160, 1.64e+05, 2.61e+05, 3.84e+05, 8.60e+05 |
| `double_well_1d_h6` | ~~`wtmetad_true_cvs`~~ **[budget-scaled pace: invalid]** | density_check | 5 | 1e+07 | 5 / 5 | 1.08e+05 | 26880, 1.08e+05, 1.08e+05, 1.88e+05, 3.23e+05 |
| `hidden_barrier_mb_control` | `trailsmd_density_obs` | density_check | 5 | 1e+07 | 5 / 5 | 1.01e+05 | 55104, 73472, 1.01e+05, 1.10e+05, 1.19e+05 |
| `hidden_barrier_mb_control` | `trailsmd_density_true` | density_check | 5 | 1e+07 | 5 / 5 | 1.84e+05 | 1.47e+05, 1.74e+05, 1.84e+05, 1.93e+05, 2.39e+05 |
| `hidden_barrier_mb_control` | `wtmetad_true_cvs_fair` | density_check | 5 | 1e+06 | 5 / 5 | 78064 | 67424, 68880, 78064, 81200, 96432 |
| `hidden_barrier_mb_control` | `least_counts` | density_check | 5 | 1e+07 | 5 / 5 | 1.29e+05 | 1.10e+05, 1.10e+05, 1.29e+05, 1.74e+05, 2.02e+05 |
| `hidden_barrier_mb_control` | `fps` | density_check | 5 | 1e+07 | 5 / 5 | 2.48e+05 | 1.47e+05, 2.02e+05, 2.48e+05, 2.57e+05, 3.31e+05 |
| `hidden_barrier_mb_control` | `plain_md` | density_check | 5 | 1e+07 | 2 / 5 | inf | 1.42e+06, 7.43e+06, never, never, never |
| `hidden_barrier_mb_control` | ~~`wtmetad_true_cvs`~~ **[budget-scaled pace: invalid]** | density_check | 5 | 1e+07 | 5 / 5 | 1.31e+06 | 1.04e+06, 1.31e+06, 1.39e+06, 1.50e+06, 2.38e+06 |
| `muller_brown_hot` | `trailsmd_density_obs` | density_check | 5 | 5e+06 | 5 / 5 | 50400 | 43200, 50400, 50400, 64800, 72000 |
| `muller_brown_hot` | `trailsmd_density_true` | density_check | 5 | 5e+06 | 5 / 5 | 64800 | 50400, 57600, 64800, 64800, 64800 |
| `muller_brown_hot` | `wtmetad_true_cvs_fair` | density_check | 5 | 5e+05 | 5 / 5 | 25120 | 19760, 19760, 25120, 28800, 37760 |
| `muller_brown_hot` | `least_counts` | density_check | 5 | 5e+06 | 5 / 5 | 64800 | 57600, 64800, 64800, 93600, 93600 |
| `muller_brown_hot` | `fps` | density_check | 5 | 5e+06 | 5 / 5 | 86400 | 72000, 79200, 86400, 93600, 1.08e+05 |
| `muller_brown_hot` | `plain_md` | density_check | 5 | 5e+06 | 5 / 5 | 2.23e+05 | 72000, 1.73e+05, 2.23e+05, 5.98e+05, 1.68e+06 |
| `muller_brown_hot` | ~~`wtmetad_true_cvs`~~ **[budget-scaled pace: invalid]** | density_check | 5 | 5e+06 | 5 / 5 | 3.07e+05 | 66880, 2.67e+05, 3.07e+05, 3.34e+05, 4.41e+05 |
| `hidden_barrier_mb` | `trailsmd_density_obs` | density_check | 3 | 3e+07 | 0 / 3 | inf | never, never, never |
| `hidden_barrier_mb` | `trailsmd_density_true` | density_check | 3 | 3e+07 | 3 / 3 | 6.20e+05 | 5.74e+05, 6.20e+05, 6.55e+05 |
| `hidden_barrier_mb` | `wtmetad_true_cvs_fair_2seg` | density_check | 3 | 6e+06 | 3 / 3 | 4.82e+05 | 4.71e+05, 4.82e+05, 5.63e+05 |
| `hidden_barrier_mb` | `plain_md` | density_check | 3 | 3e+07 | 0 / 3 | inf | never, never, never |
| `hidden_barrier_mb` | ~~`wtmetad_true_cvs`~~ **[budget-scaled pace: invalid]** | density_check | 3 | 3e+07 | 3 / 3 | 1.06e+07 | 1.03e+07, 1.06e+07, 1.27e+07 |
| `golf_course_6` | `trailsmd_density_obs` | density_check | 3 | 6e+07 | 0 / 3 | inf | never, never, never |
| `golf_course_6` | `plain_md` | fv_full | 5 | 6e+07 | 2 / 5 | inf | 3.05e+07, 3.85e+07, never, never, never |
| `golf_course_6` | ~~`wtmetad_true_cvs`~~ **[budget-scaled pace: invalid]** | fv_full | 5 | 6e+07 | 0 / 5 | inf | never, never, never, never, never |
