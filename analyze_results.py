"""Reproduce the numeric report and preview images from local sample data."""
import json
from pathlib import Path

import cv2
import numpy as np

import calib3d as hw


ROOT = Path(__file__).parent
RESULTS = ROOT / 'results'
RESULTS.mkdir(exist_ok=True)

boards = ROOT / 'data' / 'boards'
objects, images, size, names = hw.detect_board(boards, 7, 7, 0.03)
all_names = sorted(p.name for p in boards.glob('*.jpg'))
before = hw.calibrate(objects, images, size)
threshold = 1.7
keep = before[-1] <= threshold
after = hw.calibrate([o for o, k in zip(objects, keep) if k],
                     [p for p, k in zip(images, keep) if k], size)
short = hw.calibrate(objects[:15], images[:15], size)
calibration = {
    'assumed_square_m': 0.03,
    'square_scale_is_unverified': True,
    'image_size': list(size),
    'photos_total': len(all_names),
    'detected': len(names),
    'not_detected': sorted(set(all_names) - set(names)),
    'threshold_px': threshold,
    'before': {'rms_px': before[0], 'K': before[1].tolist(), 'distortion': before[2].ravel().tolist()},
    'after': {'rms_px': after[0], 'K': after[1].tolist(), 'distortion': after[2].ravel().tolist()},
    'first_15': {'rms_px': short[0], 'K': short[1].tolist(), 'distortion': short[2].ravel().tolist()},
    'per_image': [{'file': name, 'rms_before_px': float(error), 'kept': bool(k)}
                  for name, error, k in zip(names, before[-1], keep)],
}
(RESULTS / 'calibration-analysis.json').write_text(json.dumps(calibration, indent=2), encoding='utf-8')
(RESULTS / 'camera-provisional.json').write_text(json.dumps(hw.calibration_report(
    objects, images, size, threshold), indent=2), encoding='utf-8')

preview = hw.read_image(boards / names[len(names)//2])
undistorted = cv2.undistort(preview, after[1], after[2])
cv2.imwrite(str(RESULTS / 'undistort-comparison.jpg'), np.hstack((preview, undistorted)))

stereo = {}
for case in ('case1', 'case2', 'case3'):
    folder = ROOT / 'sample_data' / case
    left = hw.read_image(folder / 'left.png')
    right = hw.read_image(folder / 'right.png')
    with np.load(folder / 'gt.npz', allow_pickle=False) as data:
        truth, valid, K = data['disparity'], data['valid'], data['K']
        f, baseline, doffs = K[0, 0], float(data['baseline_m']), float(data['doffs'])
    trials = []
    for num_disparities, block_size in ((16, 3), (32, 3), (32, 5), (48, 5)):
        disp = hw.sgbm(left, right, num_disparities, block_size)
        metrics = hw.disparity_metrics(disp, truth, valid)
        trials.append({'num_disparities': num_disparities, 'block_size': block_size,
                       'P1': 8*block_size**2, 'P2': 32*block_size**2, **metrics})
        if (num_disparities, block_size) == (32, 5):
            depth = hw.stereo_depth(disp, f, baseline, doffs)
            gt_depth = hw.stereo_depth(truth, f, baseline, doffs)
            covered = valid & np.isfinite(depth) & np.isfinite(gt_depth)
            depth_mae = float(np.mean(np.abs(depth[covered] - gt_depth[covered])))
            coverage = float(100*covered.sum()/valid.sum())
            scale = np.nanpercentile(disp, 95)
            disp_view = np.nan_to_num(disp/scale*255, nan=0).clip(0, 255).astype(np.uint8)
            cv2.imwrite(str(RESULTS / f'{case}-disparity.png'), disp_view)
            np.savez_compressed(RESULTS / f'{case}-depth.npz', disparity_px=disp, depth_m=depth)
            hw.write_ply(RESULTS / f'{case}-cloud.ply', hw.point_cloud(depth, K), left)
    stereo[case] = {'focal_px': float(f), 'baseline_m': baseline, 'doffs_px': doffs,
                    'selected_depth_mae_m': depth_mae, 'selected_depth_coverage_pct': coverage,
                    'trials': trials}

(RESULTS / 'stereo-analysis.json').write_text(json.dumps(stereo, indent=2), encoding='utf-8')
print(json.dumps({'photos_detected': len(names), 'rms_before': before[0],
                  'rms_after': after[0], 'stereo': stereo}, ensure_ascii=False))
