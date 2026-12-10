# Baseline benchmark summary

basins found at budget: median [Q1, Q3] over seeds; edge recall, revisit fraction and above-cap fraction: mean over seeds (`-` = landscape has no truth edges).

| landscape | budget (steps) | seeds | method | basins found | edge recall | revisit | above cap |
|---|---|---|---|---|---|---|---|
| anisotropic_mb | 2.50e+06 | 20 | fps | 3 [3, 3] / 3 | 1.00 | 0.40 | 0.000 |
| anisotropic_mb | 2.50e+06 | 20 | least_counts | 3 [3, 3] / 3 | 0.97 | 0.44 | 0.000 |
| anisotropic_mb | 2.50e+06 | 20 | pathgennie_escape | 1 [1, 1] / 3 | 0.07 | 0.74 | 0.000 |
| anisotropic_mb | 2.50e+06 | 20 | plain_md | 1 [1, 1] / 3 | 0.12 | 0.75 | 0.000 |
| anisotropic_mb | 2.50e+06 | 20 | wtmetad_true_cvs | 3 [3, 3] / 3 | 1.00 | 0.23 | 0.000 |
| curved_valley | 8.00e+06 | 10 | fps | 2 [2, 2] / 2 | 0.00 | 0.57 | 0.000 |
| curved_valley | 8.00e+06 | 10 | least_counts | 2 [2, 2] / 2 | 0.00 | 0.58 | 0.000 |
| curved_valley | 8.00e+06 | 10 | pathgennie_escape | 2 [1, 2] / 2 | 0.10 | 0.73 | 0.000 |
| curved_valley | 8.00e+06 | 10 | plain_md | 1 [1, 1] / 2 | 0.00 | 0.76 | 0.000 |
| curved_valley | 8.00e+06 | 10 | wtmetad_true_cvs | 2 [2, 2] / 2 | 1.00 | 0.29 | 0.000 |
| embedded_switches | 1.50e+06 | 20 | fps | 6 [6, 8] / 32 | 0.08 | 0.78 | 0.000 |
| embedded_switches | 1.50e+06 | 20 | least_counts | 6 [5, 6] / 32 | 0.06 | 0.78 | 0.000 |
| embedded_switches | 1.50e+06 | 20 | pathgennie_escape | 6 [6, 7] / 32 | 0.08 | 0.68 | 0.000 |
| embedded_switches | 1.50e+06 | 20 | plain_md | 6 [5, 6] / 32 | 0.07 | 0.78 | 0.000 |
| embedded_switches | 1.50e+06 | 20 | wtmetad_true_cvs | 14 [12, 15] / 32 | 0.22 | 0.65 | 0.000 |
| entropic_maze | 1.00e+06 | 20 | fps | 4 [4, 4] / 4 | 0.28 | 0.33 | 0.000 |
| entropic_maze | 1.00e+06 | 20 | least_counts | 4 [4, 4] / 4 | 0.32 | 0.37 | 0.000 |
| entropic_maze | 1.00e+06 | 20 | pathgennie_escape | 4 [4, 4] / 4 | 0.28 | 0.43 | 0.000 |
| entropic_maze | 1.00e+06 | 20 | plain_md | 4 [3, 4] / 4 | 0.35 | 0.29 | 0.000 |
| entropic_maze | 1.00e+06 | 20 | wtmetad_true_cvs | 4 [4, 4] / 4 | 0.67 | 0.42 | 0.000 |
| golf_course_10 | 2.50e+06 | 10 | fps | 0 [0, 0] / 4 | - | 0.00 | 0.000 |
| golf_course_10 | 2.50e+06 | 10 | least_counts | 0 [0, 0] / 4 | - | 0.00 | 0.000 |
| golf_course_10 | 2.50e+06 | 10 | pathgennie_escape | 0 [0, 0] / 4 | - | 0.00 | 0.000 |
| golf_course_10 | 2.50e+06 | 10 | plain_md | 0 [0, 0] / 4 | - | 0.00 | 0.000 |
| golf_course_10 | 2.50e+06 | 10 | wtmetad_true_cvs | 0 [0, 0] / 4 | - | 0.00 | 0.000 |
| golf_course_6 | 2.50e+06 | 20 | fps | 0 [0, 0] / 4 | - | 0.00 | 0.000 |
| golf_course_6 | 2.50e+06 | 20 | least_counts | 0 [0, 0] / 4 | - | 0.00 | 0.000 |
| golf_course_6 | 2.50e+06 | 20 | pathgennie_escape | 0 [0, 0] / 4 | - | 0.00 | 0.000 |
| golf_course_6 | 2.50e+06 | 20 | plain_md | 0 [0, 0] / 4 | - | 0.00 | 0.000 |
| golf_course_6 | 2.50e+06 | 20 | wtmetad_true_cvs | 0 [0, 0] / 4 | - | 0.00 | 0.000 |
| hidden_barrier_mb | 2.50e+06 | 20 | fps | 3 [2, 3] / 6 | 0.12 | 0.27 | 0.000 |
| hidden_barrier_mb | 2.50e+06 | 20 | least_counts | 3 [3, 3] / 6 | 0.17 | 0.30 | 0.000 |
| hidden_barrier_mb | 2.50e+06 | 20 | pathgennie_escape | 1 [1, 1] / 6 | 0.00 | 0.69 | 0.000 |
| hidden_barrier_mb | 2.50e+06 | 20 | plain_md | 1 [1, 2] / 6 | 0.01 | 0.69 | 0.000 |
| hidden_barrier_mb | 2.50e+06 | 20 | wtmetad_true_cvs | 6 [6, 6] / 6 | 0.78 | 0.19 | 0.000 |
| hidden_barrier_mb_control | 2.50e+06 | 20 | fps | 3 [3, 3] / 3 | 0.90 | 0.36 | 0.000 |
| hidden_barrier_mb_control | 2.50e+06 | 20 | least_counts | 3 [3, 3] / 3 | 0.62 | 0.37 | 0.000 |
| hidden_barrier_mb_control | 2.50e+06 | 20 | pathgennie_escape | 3 [2, 3] / 3 | 0.53 | 0.67 | 0.000 |
| hidden_barrier_mb_control | 2.50e+06 | 20 | plain_md | 1 [1, 1] / 3 | 0.12 | 0.70 | 0.000 |
| hidden_barrier_mb_control | 2.50e+06 | 20 | wtmetad_true_cvs | 3 [3, 3] / 3 | 1.00 | 0.26 | 0.000 |
| many_basin | 1.50e+06 | 20 | fps | 21 [21, 21] / 21 | - | 0.06 | 0.000 |
| many_basin | 1.50e+06 | 20 | least_counts | 18 [17, 19] / 21 | - | 0.06 | 0.000 |
| many_basin | 1.50e+06 | 20 | pathgennie_escape | 16 [16, 17] / 21 | - | 0.28 | 0.000 |
| many_basin | 1.50e+06 | 20 | plain_md | 15 [14, 16] / 21 | - | 0.39 | 0.000 |
| many_basin | 1.50e+06 | 20 | wtmetad_true_cvs | 19 [18, 19] / 21 | - | 0.16 | 0.000 |
| mechanism_switch | 1.00e+07 | 10 | fps | 3 [3, 3] / 3 | 0.15 | 0.46 | 0.000 |
| mechanism_switch | 1.00e+07 | 10 | least_counts | 2 [2, 2] / 3 | 0.20 | 0.62 | 0.000 |
| mechanism_switch | 1.00e+07 | 10 | pathgennie_escape | 1 [1, 2] / 3 | 0.05 | 0.63 | 0.000 |
| mechanism_switch | 1.00e+07 | 10 | plain_md | 1 [1, 2] / 3 | 0.05 | 0.63 | 0.000 |
| mechanism_switch | 1.00e+07 | 10 | wtmetad_true_cvs | 3 [3, 3] / 3 | 1.00 | 0.13 | 0.000 |
| muller_brown | 2.50e+06 | 20 | fps | 3 [3, 3] / 3 | 0.97 | 0.38 | 0.000 |
| muller_brown | 2.50e+06 | 20 | least_counts | 3 [3, 3] / 3 | 0.72 | 0.38 | 0.000 |
| muller_brown | 2.50e+06 | 20 | pathgennie_escape | 3 [2, 3] / 3 | 0.33 | 0.73 | 0.000 |
| muller_brown | 2.50e+06 | 20 | plain_md | 1 [1, 1] / 3 | 0.07 | 0.75 | 0.000 |
| muller_brown | 2.50e+06 | 20 | wtmetad_true_cvs | 3 [3, 3] / 3 | 1.00 | 0.23 | 0.000 |
| wolfe_quapp | 1.20e+06 | 20 | fps | 3 [3, 3] / 3 | 0.40 | 0.43 | 0.000 |
| wolfe_quapp | 1.20e+06 | 20 | least_counts | 3 [3, 3] / 3 | 0.33 | 0.45 | 0.000 |
| wolfe_quapp | 1.20e+06 | 20 | pathgennie_escape | 3 [3, 3] / 3 | 0.33 | 0.58 | 0.000 |
| wolfe_quapp | 1.20e+06 | 20 | plain_md | 1 [1, 2] / 3 | 0.10 | 0.74 | 0.000 |
| wolfe_quapp | 1.20e+06 | 20 | wtmetad_true_cvs | 3 [3, 3] / 3 | 1.00 | 0.28 | 0.000 |

## Kaplan-Meier median first-visit step per basin (censored at budget; inf = median not reached)

- anisotropic_mb / fps: 0:0, 1:800288, 2:865280
- anisotropic_mb / least_counts: 0:0, 1:313568, 2:340608
- anisotropic_mb / pathgennie_escape: 0:0, 1:inf, 2:inf
- anisotropic_mb / plain_md: 0:0, 1:inf, 2:inf
- anisotropic_mb / wtmetad_true_cvs: 0:0, 1:274752, 2:298944
- curved_valley / fps: 0:0, 1:523872
- curved_valley / least_counts: 0:0, 1:277344
- curved_valley / pathgennie_escape: 0:0, 1:2815812
- curved_valley / plain_md: 0:0, 1:inf
- curved_valley / wtmetad_true_cvs: 0:0, 1:853344
- embedded_switches / fps: 0:0, 1:69120, 2:184320, 3:720000, 4:1163520, 5:inf, 6:inf, 7:inf ...
- embedded_switches / least_counts: 0:0, 1:97920, 2:224640, 3:1180800, 4:inf, 5:inf, 6:inf, 7:inf ...
- embedded_switches / pathgennie_escape: 0:0, 1:60480, 2:451440, 3:474480, 4:inf, 5:inf, 6:inf, 7:1491840 ...
- embedded_switches / plain_md: 0:0, 1:80640, 2:138240, 3:950400, 4:inf, 5:inf, 6:inf, 7:inf ...
- embedded_switches / wtmetad_true_cvs: 0:0, 1:34560, 2:136160, 3:252960, 4:328640, 5:469120, 6:1318880, 7:1167520 ...
- entropic_maze / fps: 0:0, 1:80000, 2:173376, 3:360064
- entropic_maze / least_counts: 0:0, 1:73344, 2:146688, 3:306752
- entropic_maze / pathgennie_escape: 0:0, 1:84168, 2:168336, 3:349984
- entropic_maze / plain_md: 0:0, 1:80000, 2:200000, 3:753536
- entropic_maze / wtmetad_true_cvs: 0:0, 1:49920, 2:106592, 3:220032
- golf_course_10 / fps: 0:inf, 1:inf, 2:inf, 3:inf
- golf_course_10 / least_counts: 0:inf, 1:inf, 2:inf, 3:inf
- golf_course_10 / pathgennie_escape: 0:inf, 1:inf, 2:inf, 3:inf
- golf_course_10 / plain_md: 0:inf, 1:inf, 2:inf, 3:inf
- golf_course_10 / wtmetad_true_cvs: 0:inf, 1:inf, 2:inf, 3:inf
- golf_course_6 / fps: 0:inf, 1:inf, 2:inf, 3:inf
- golf_course_6 / least_counts: 0:inf, 1:inf, 2:inf, 3:inf
- golf_course_6 / pathgennie_escape: 0:inf, 1:inf, 2:inf, 3:inf
- golf_course_6 / plain_md: 0:inf, 1:inf, 2:inf, 3:inf
- golf_course_6 / wtmetad_true_cvs: 0:inf, 1:inf, 2:inf, 3:inf
- hidden_barrier_mb / fps: 0:0, 1:1952960, 2:1975936, 3:inf, 4:inf, 5:inf
- hidden_barrier_mb / least_counts: 0:0, 1:1033920, 2:1056896, 3:inf, 4:inf, 5:inf
- hidden_barrier_mb / pathgennie_escape: 0:0, 1:inf, 2:inf, 3:inf, 4:inf, 5:inf
- hidden_barrier_mb / plain_md: 0:0, 1:inf, 2:inf, 3:inf, 4:inf, 5:inf
- hidden_barrier_mb / wtmetad_true_cvs: 0:0, 1:2207424, 2:1987776, 3:280128, 4:873984, 5:1040928
- hidden_barrier_mb_control / fps: 0:0, 1:165312, 2:192864
- hidden_barrier_mb_control / least_counts: 0:0, 1:91840, 2:119392
- hidden_barrier_mb_control / pathgennie_escape: 0:0, 1:896588, 2:1462552
- hidden_barrier_mb_control / plain_md: 0:0, 1:inf, 2:inf
- hidden_barrier_mb_control / wtmetad_true_cvs: 0:0, 1:487392, 2:514272
- many_basin / fps: 0:0, 1:86400, 2:57600, 3:115200, 4:86400, 5:259200, 6:57600, 7:172800 ...
- many_basin / least_counts: 0:0, 1:144000, 2:96000, 3:211200, 4:249600, 5:950400, 6:86400, 7:364800 ...
- many_basin / pathgennie_escape: 0:0, 1:326400, 2:60000, 3:692400, 4:488400, 5:inf, 6:366000, 7:304800 ...
- many_basin / plain_md: 0:0, 1:163200, 2:96000, 3:288000, 4:288000, 5:inf, 6:96000, 7:1046400 ...
- many_basin / wtmetad_true_cvs: 0:0, 1:278880, 2:64800, 3:177280, 4:157760, 5:inf, 6:69120, 7:404320 ...
- mechanism_switch / fps: 0:0, 1:1849408, 2:3948736
- mechanism_switch / least_counts: 0:0, 1:5048384, 2:inf
- mechanism_switch / pathgennie_escape: 0:0, 1:inf, 2:inf
- mechanism_switch / plain_md: 0:0, 1:inf, 2:inf
- mechanism_switch / wtmetad_true_cvs: 0:0, 1:1341248, 2:3953056
- muller_brown / fps: 0:0, 1:122400, 2:144000
- muller_brown / least_counts: 0:0, 1:72000, 2:93600
- muller_brown / pathgennie_escape: 0:0, 1:1774800, 2:2156400
- muller_brown / plain_md: 0:0, 1:inf, 2:inf
- muller_brown / wtmetad_true_cvs: 0:0, 1:280064, 2:306816
- wolfe_quapp / fps: 0:0, 1:57600, 2:48000
- wolfe_quapp / least_counts: 0:0, 1:28800, 2:35200
- wolfe_quapp / pathgennie_escape: 0:0, 1:298800, 2:163200
- wolfe_quapp / plain_md: 0:0, 1:inf, 2:inf
- wolfe_quapp / wtmetad_true_cvs: 0:0, 1:178400, 2:168320
