### A.1. Transmission: original split, five paired seed blocks
Each interval is a 95% paired seed percentile interval. Spectral scores are dimensionless; causal differences are in nats.
| Generation | Soft accuracy % [95% interval] | Spectral soft − shuffle [95% interval] | Causal soft − shuffle [95% interval] |
|---|---|---|---|
| 1 | 99.3 [98.0, 100.0] | 0.656 [0.350, 0.923] | 0.885 [0.188, 1.433] |
| 2 | 99.9 [99.8, 100.0] | 0.994 [0.832, 1.140] | 1.418 [1.123, 1.701] |
| 3 | 99.6 [99.1, 99.9] | 0.999 [0.804, 1.207] | 1.503 [1.259, 1.690] |
| 4 | 99.9 [99.8, 100.0] | 1.104 [0.874, 1.316] | 1.556 [1.139, 1.949] |
| 5 | 99.4 [98.7, 99.7] | 0.926 [0.773, 1.097] | 1.299 [0.969, 1.557] |
| 6 | 99.5 [99.0, 100.0] | 0.658 [0.328, 0.987] | 0.792 [0.279, 1.257] |
| 7 | 99.5 [99.0, 99.8] | 0.937 [0.759, 1.196] | 1.236 [1.041, 1.471] |
| 8 | 99.6 [99.4, 99.9] | 0.848 [0.643, 1.131] | 1.048 [0.753, 1.455] |
| 9 | 99.9 [99.7, 100.0] | 0.692 [0.478, 0.915] | 0.949 [0.575, 1.381] |
| 10 | 99.9 [99.7, 100.0] | 0.939 [0.855, 1.021] | 1.209 [1.005, 1.423] |
### A.2. Fixed-budget arithmetic: five seeds on each of two splits
Accuracy values are percentages, with stratified 95% seed intervals. G10 contrasts are computed within paired blocks, not by subtracting the endpoints of arm-level error bars.
| Gen. | Adaptive | Local random | Global random | Frozen search | Fixed founder |
|---|---|---|---|---|---|
| 1 | 42.3 [37.2, 47.4] | 26.2 [19.1, 34.4] | 35.5 [26.1, 44.9] | 42.3 [37.2, 47.4] | 18.3 [15.6, 20.8] |
| 2 | 61.9 [57.1, 66.3] | 32.0 [24.1, 40.8] | 49.3 [41.7, 55.4] | 36.7 [31.5, 41.6] | 15.9 [13.2, 18.5] |
| 3 | 87.7 [82.7, 92.7] | 45.7 [38.6, 55.0] | 61.4 [50.0, 73.0] | 67.2 [61.3, 73.4] | 19.8 [16.7, 23.0] |
| 4 | 89.1 [84.8, 93.3] | 48.7 [41.7, 56.2] | 63.5 [55.1, 72.6] | 64.5 [60.8, 68.5] | 20.4 [18.0, 23.3] |
| 5 | 92.2 [88.8, 95.4] | 58.7 [50.2, 68.1] | 70.9 [62.0, 80.2] | 66.9 [60.0, 73.5] | 19.1 [15.4, 23.1] |
| 6 | 91.9 [88.4, 95.1] | 60.0 [49.2, 71.9] | 74.4 [65.5, 83.4] | 59.9 [54.4, 65.5] | 20.2 [16.6, 23.9] |
| 7 | 93.4 [91.2, 95.2] | 57.3 [45.6, 70.3] | 74.5 [65.2, 83.6] | 63.6 [56.3, 70.7] | 17.8 [15.3, 20.2] |
| 8 | 91.9 [88.6, 94.5] | 61.9 [51.4, 74.3] | 76.4 [66.9, 85.5] | 61.5 [56.0, 66.8] | 16.7 [14.5, 18.8] |
| 9 | 94.5 [92.2, 96.7] | 65.9 [54.4, 78.6] | 88.3 [84.6, 91.9] | 62.0 [56.4, 67.5] | 21.7 [19.4, 24.0] |
| 10 | 91.6 [88.1, 94.6] | 71.0 [59.8, 82.7] | 86.0 [80.2, 91.2] | 63.2 [56.0, 70.2] | 16.1 [13.5, 18.7] |
| Adaptive G10 comparison | Difference, pp [95% interval] | Positive blocks |
|---|---|---|
| local random | 20.6 [9.7, 30.7] | 7/10 |
| global random | 5.6 [-0.7, 12.5] | 8/10 |
| frozen search | 28.4 [21.9, 34.7] | 10/10 |
| fixed | 75.5 [73.2, 78.0] | 10/10 |
| g10 minus g1 | 49.3 [41.9, 56.3] | not tabulated |
### A.3. Matched live-teacher minus founder effect, expanded
All factorial cells are averaged within the same seed before stratified resampling; arithmetic changes are percentage points.
| Mode | Arithmetic difference, pp | Phase-score difference | Causal difference, nats |
|---|---|---|---|
| 1 | 6.0 [4.4, 7.7] | -0.263 [-0.301, -0.228] | -0.326 [-0.370, -0.284] |
| 7 | 6.2 [5.1, 7.4] | -0.267 [-0.295, -0.244] | -0.327 [-0.352, -0.307] |
### A.4. Repair after ten further handoffs: five independent seed blocks
Accuracy and causal contrast pool both modes within the five seed blocks. Gate counts are descriptive across 20 mode-by-seed-by-restart children, not 20 independent bootstrap units.
| Repair | Arithmetic % | Signed causal contrast | Passes | Paired change, pp | Paired causal change |
|---|---|---|---|---|---|
| live | 96.5 [94.4, 97.7] | 0.114 [0.083, 0.145] | 15/20 | 0.0 [0.0, 0.0] | 0.000 [0.000, 0.000] |
| blend05 | 96.1 [93.9, 97.9] | 0.238 [0.199, 0.276] | 19/20 | -0.3 [-1.4, 0.6] | 0.124 [0.092, 0.151] |
| blend10 | 95.4 [92.6, 97.4] | 0.286 [0.242, 0.331] | 20/20 | -1.0 [-2.0, -0.1] | 0.173 [0.131, 0.215] |
| floor165 | 95.9 [94.1, 97.4] | 0.231 [0.195, 0.262] | 19/20 | -0.6 [-1.6, 0.6] | 0.118 [0.093, 0.155] |
| floor190 | 95.6 [93.3, 97.8] | 0.259 [0.221, 0.294] | 19/20 | -0.9 [-2.0, 0.7] | 0.145 [0.116, 0.179] |
| floor225 | 94.2 [91.3, 97.0] | 0.289 [0.255, 0.323] | 19/20 | -2.3 [-4.1, -0.3] | 0.175 [0.144, 0.206] |
| late_floor225 | 94.5 [91.7, 97.0] | 0.287 [0.253, 0.322] | 19/20 | -2.0 [-3.2, -0.3] | 0.173 [0.143, 0.203] |
| late_rival225 | 85.8 [80.5, 89.6] | -0.332 [-0.411, -0.259] | 0/20 | -10.7 [-13.9, -7.9] | -0.446 [-0.517, -0.378] |
| founder | 89.2 [84.2, 92.6] | 0.428 [0.385, 0.468] | 20/20 | -7.2 [-10.1, -5.1] | 0.314 [0.273, 0.363] |
| Repair | Mode 1 accuracy % | Mode 1 causal | Mode 7 accuracy % | Mode 7 causal |
|---|---|---|---|---|
| live | 94.9 [90.8, 97.8] | 0.071 [0.028, 0.114] | 98.0 [97.1, 99.0] | 0.157 [0.080, 0.235] |
| blend05 | 95.3 [91.5, 97.6] | 0.214 [0.192, 0.232] | 97.0 [95.3, 98.5] | 0.261 [0.168, 0.347] |
| blend10 | 93.9 [88.8, 97.4] | 0.255 [0.240, 0.269] | 97.0 [95.9, 98.2] | 0.318 [0.228, 0.411] |
| floor165 | 94.7 [90.9, 96.9] | 0.210 [0.163, 0.259] | 97.1 [95.7, 98.7] | 0.253 [0.167, 0.338] |
| floor190 | 94.7 [90.7, 97.5] | 0.235 [0.194, 0.275] | 96.4 [95.1, 98.3] | 0.282 [0.180, 0.385] |
| floor225 | 92.7 [88.0, 96.6] | 0.266 [0.229, 0.303] | 95.7 [93.6, 97.8] | 0.312 [0.208, 0.416] |
| late_floor225 | 93.1 [88.5, 96.9] | 0.261 [0.223, 0.298] | 95.8 [94.2, 97.9] | 0.313 [0.213, 0.414] |
| late_rival225 | 81.3 [69.9, 89.1] | -0.348 [-0.465, -0.231] | 90.2 [88.1, 92.0] | -0.317 [-0.378, -0.212] |
| founder | 87.8 [78.2, 93.8] | 0.400 [0.374, 0.429] | 90.7 [88.2, 93.9] | 0.455 [0.348, 0.550] |
### A.5. Display conventions
The two expanded-uncertainty figures use within-split seed blocks; markers are means, bars are percentile intervals. The following five-page mechanism atlas is the earlier first-edition figure set and retains original sample counts in captions.
