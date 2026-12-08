# HW4 — Camera calibration and 3D measurement

Completed implementation of the eight functions in the [course template](https://github.com/afanasyspb/iu-intro-cv/tree/main/homeworks/hw4-calib3d). See [REPORT.md](REPORT.md) for experiments, commands, results, and remaining physical scale limitation.

The 25 supplied chessboard photos are in `data/boards/`. The board has 7×7 inner corners. `results/` contains reproduced calibration and stereo outputs; run `analyze_results.py` to regenerate them.

The user chose **0.03 m per square** for these calculations; that length has not been checked with a ruler. Distances from the user's photos are valid in metres only if the physical square is 30 mm. The synthetic stereo cases have known scale and are unaffected.
