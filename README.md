# HW4 — Camera calibration and 3D measurement

Completed implementation of the eight functions in the [course template](https://github.com/afanasyspb/iu-intro-cv/tree/main/homeworks/hw4-calib3d). See [REPORT.md](REPORT.md) for experiments, commands, results, and remaining physical scale limitation.

The 25 supplied chessboard photos are in `data/boards/`. The board has 7×7 inner corners. `results/` contains reproduced calibration and stereo outputs; run `analyze_results.py` to regenerate them.

The physical checker square size has not been supplied. All values labeled “m” from the user's photos use a **provisional 0.03 m square**, so they must be recalculated before reporting real world distances. The synthetic stereo cases have known scale and are unaffected.
