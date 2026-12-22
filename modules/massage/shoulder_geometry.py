"""Single-view refinement for a stationary, upright DaBai mannequin.

Work in metres in a temporary, rough shoulder frame centred between shoulders.
Only measured samples enter the surface fit. Guard samples are for collision
screening only, including regions of unknown visibility above the shoulders.
"""
import cv2
import numpy as np
from scipy import ndimage


def _fuse(depth):
    # Ignore missing samples, but require a majority at a consistent distance.
    valid = np.isfinite(depth) & (depth > 0)
    samples = np.sort(np.where(valid, depth, np.inf), axis=0)
    count = valid.sum(axis=0)
    z = np.take_along_axis(samples, (count // 2)[None], axis=0)[0]
    z = np.where(count, z, 0.)
    support = (valid & (np.abs(depth - z) <= .006)).sum(axis=0)
    # Distant background may be noisy by centimetres and still clear the foreground.
    far = (valid & (depth > .85)).sum(axis=0) > len(depth) / 2
    return np.where(far, .85, np.where(support > len(depth) / 2, z, 0.))


def _connected(points, span):
    x, y, z = points.T
    roi = points[(abs(x) < .72 * span) & (y > -.115) & (y < .105)
                 & (z > -.095) & (z < .155)]
    if len(roi) < 1200:
        raise ValueError("肩背有效深度不足，请检查遮挡和拍照角度")
    # One measured point per occupied cell. No interpolation across holes.
    cells, ids = np.unique(np.floor(roi / .004).astype(int), axis=0, return_index=True)
    cells -= cells.min(axis=0)
    grid = np.zeros(cells.max(axis=0) + 1, bool)
    grid[tuple(cells.T)] = True
    labels, _ = ndimage.label(grid, np.ones((3, 3, 3)))
    groups = labels[tuple(cells.T)]
    xyz = roi[ids]
    winners = []
    for side in (-1, 1):
        near = np.linalg.norm(xyz - [side * span / 2, 0., 0.], axis=1) < .035
        if near.sum() < 45:
            raise ValueError("肩点附近实测点不足，无法修正双肩")
        winners.append(np.bincount(groups[near]).argmax())
    if winners[0] != winners[1]:
        raise ValueError("双肩不在同一片连续点云上，请检查遮挡或背景干扰")
    return xyz[groups == winners[0]]


def _crest(xyz, anchor, side):
    """Fit each shoulder using only the local patch around its RTMPose prior."""
    mask = (np.abs(xyz - anchor) < [.03, .03, .035]).all(axis=1)
    p = xyz[mask] - anchor
    if len(p) < 50:
        raise ValueError("肩点附近的曲面深度不足")
    # Robust local quadratic shoulder surface. Reject degenerate/vertical patches.
    x, y, z = p.T / .03
    A = np.column_stack((np.ones(len(p)), x, y, x*x, x*y, y*y))
    keep = np.ones(len(p), bool)
    for _ in range(3):
        coef, _, rank, _ = np.linalg.lstsq(A[keep], z[keep], rcond=None)
        residual = abs(A @ coef - z) * .03
        keep = residual < .006
        if rank != 6 or keep.sum() < max(40, .6 * len(p)):
            raise ValueError("肩背曲面拟合不稳定，请检查深度遮挡")
    rms = np.sqrt(np.mean(residual[keep]**2))
    # Prefer a high, lateral point, with a quadratic penalty for leaving RTMPose.
    score = A @ coef + .35 * side * x - .6 * (x*x + y*y)
    crest = np.median(p[keep & (score >= np.percentile(score[keep], 90))], axis=0)
    # Blend tangential coordinates with the prior, then project onto the fit.
    a, b = crest[:2] / .03 * .5
    h = np.array([1., a, b, a*a, a*b, b*b]) @ coef
    correction = .03 * np.array([a, b, h])
    if (not np.isfinite(correction).all() or np.linalg.norm(correction) > .020
            or np.sum(np.linalg.norm(p - correction, axis=1) < .012) < 8):
        raise ValueError("肩点修正超过 20 mm 或缺少附近实测点，请重新拍照")
    return anchor + correction, anchor + crest, rms


def _guard(span, depth, camera, K, D):
    """Screen occupied and unseen voxels above the shoulder line independently of the fit."""
    step = .006
    grid = np.mgrid[-span/2:span/2:step, -.10:.085:step, .03:.16:step].reshape(3, -1).T
    # A valid far reading clears a ray. Occlusion or missing depth cannot clear it.
    cam = (grid - camera[:3, 3]) @ camera[:3, :3]
    uv = cv2.projectPoints(cam, np.zeros(3), np.zeros(3), K, D)[0].reshape(-1, 2)
    u, v = np.rint(uv).astype(int).T
    inside = ((u >= 0) & (u < depth.shape[1]) & (v >= 0) & (v < depth.shape[0])
              & (cam[:, 2] > 0))
    seen = np.zeros(len(grid))
    seen[inside] = depth[v[inside], u[inside]]
    # Protect every observed surface within the grid, regardless of anatomy.
    # Include a voxel of depth uncertainty on either side of a measured return.
    distance = seen - cam[:, 2]
    kind = np.select((seen == 0., np.abs(distance) <= step, distance < -step),
                     (2, 1, 3)).astype(np.uint8)
    return grid[kind > 0], kind[kind > 0]


def refine(depth, registration, base_camera, pair, rotation):
    center = pair.mean(axis=0)
    span = np.linalg.norm(pair[1]-pair[0])
    camera = base_camera @ registration.cd
    camera[:3, 3] -= center
    camera[:3] = rotation.T @ camera[:3]
    fused = _fuse(depth)
    z = fused[registration.y, registration.x]
    use = (z > .32) & (z < .85)
    points = (registration.rays[use] * z[use, None]) @ camera[:3, :3].T + camera[:3, 3]
    cloud = _connected(points, span)
    corrected, peaks, rms = zip(*[
        _crest(cloud, (p-center) @ rotation, side) for p, side in zip(pair, (-1, 1))])
    guard, kind = _guard(span, fused, camera, registration.kd, registration.dd)
    def base(points):
        return np.asarray(points) @ rotation.T + center
    # Retain the guard field name for existing plan and simulation consumers.
    return dict(rough_shoulders_base_m=pair, shoulders_base_m=base(corrected),
                shoulder_crests_base_m=base(peaks), surface_fit_rms_mm=np.array(rms)*1000.,
                neck_guard_base_m=base(guard),
                unknown_voxel_count=int((kind != 1).sum()), cloud=base(cloud))
