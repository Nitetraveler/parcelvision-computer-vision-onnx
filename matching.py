"""ORB feature matching and RANSAC homography estimation."""
import cv2
import numpy as np


def match_and_estimate(template_bgr, scene_bgr,
                       ratio=0.75, ransac_px=5.0):
    orb = cv2.ORB_create(nfeatures=3000)

    template = cv2.cvtColor(template_bgr, cv2.COLOR_BGR2GRAY)
    scene = cv2.cvtColor(scene_bgr, cv2.COLOR_BGR2GRAY)

    kp1, des1 = orb.detectAndCompute(template, None)
    kp2, des2 = orb.detectAndCompute(scene, None)

    if des1 is None or des2 is None:
        raise RuntimeError('Missing ORB descriptors')

    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    pairs = matcher.knnMatch(des1, des2, k=2)

    good = [
        p[0] for p in pairs
        if len(p) == 2 and p[0].distance < ratio * p[1].distance
    ]

    if len(good) < 10:
        raise RuntimeError(f'Insufficient matches: {len(good)}')

    src = np.float32([
        kp1[m.queryIdx].pt for m in good
    ]).reshape(-1, 1, 2)

    dst = np.float32([
        kp2[m.trainIdx].pt for m in good
    ]).reshape(-1, 1, 2)

    H, mask = cv2.findHomography(
        src, dst, cv2.RANSAC, ransac_px
    )

    if H is None:
        raise RuntimeError('Homography estimation failed')

    # Refine the feature-based estimate using photometric alignment.
    h, w = template.shape

    rectified = cv2.warpPerspective(
        scene, np.linalg.inv(H), (w, h)
    )

    valid = np.zeros((h, w), np.uint8)
    valid[10:-10, 10:-10] = 255

    criteria = (
        cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
        100, 1e-6
    )

    try:
        cc, delta = cv2.findTransformECC(
            template,
            rectified,
            np.eye(3, dtype=np.float32),
            cv2.MOTION_HOMOGRAPHY,
            criteria,
            valid,
            5
        )

        candidate = H @ delta

        if np.isfinite(candidate).all() and abs(candidate[2, 2]) > 1e-9:
            H = candidate / candidate[2, 2]

    except cv2.error:
        # Retain the valid RANSAC estimate if refinement fails.
        pass

    return H, {
        'kp_template': len(kp1),
        'kp_scene': len(kp2),
        'good_matches': len(good),
        'inliers': int(mask.sum())
    }
