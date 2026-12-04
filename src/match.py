from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from segment import CROP_SIZE, segment_coins
from detect_circles import load_image

ROOT = Path(__file__).resolve().parent.parent


TWO_LEVA_RADIUS_PX = 54

_clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
_sift = cv2.SIFT_create(nfeatures=0, contrastThreshold=0.02)

_mask = np.zeros((CROP_SIZE, CROP_SIZE), np.uint8)
cv2.circle(_mask, (CROP_SIZE // 2, CROP_SIZE // 2), int(CROP_SIZE / 2 * 0.95), 255, -1)


_inner_mask = np.zeros((CROP_SIZE, CROP_SIZE), np.uint8)
cv2.circle(_inner_mask, (CROP_SIZE // 2, CROP_SIZE // 2), int(CROP_SIZE / 2 * 0.8), 255, -1)


@dataclass
class Reference:
    name: str
    value: int
    radius: float
    saturation: float
    keypoints: list
    descriptors: np.ndarray


def mean_saturation(crop):
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    return float(hsv[..., 1][_inner_mask > 0].mean())


def compute_features(crop):
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    gray = _clahe.apply(gray)
    return _sift.detectAndCompute(gray, _mask)


_ROW = [("1 ст.", 1), ("2 ст.", 2), ("5 ст.", 5), ("10 ст.", 10),
        ("20 ст.", 20), ("50 ст.", 50), ("1 лв.", 100)]


def build_references(images_dir=ROOT / "images"):
    refs = []

    coins = segment_coins(load_image(images_dir / "moneti_present_all.jpg"))
    assert len(coins) == 14, f"очаквам 14 монети, намерени са {len(coins)}"
    for i, (label, value) in enumerate(_ROW):
        for coin, side in ((coins[i], "лице"), (coins[i + 7], "гръб")):
            refs.append(_make_reference(f"{label} ({side})", value, coin.radius, coin.crop))

    coins2 = segment_coins(load_image(images_dir / "moneti_2lv.jpg"))
    assert len(coins2) == 2, f"очаквам 2 монети, намерени са {len(coins2)}"
    refs.append(_make_reference("2 лв. (гръб)", 200, TWO_LEVA_RADIUS_PX, coins2[0].crop))
    refs.append(_make_reference("2 лв. (лице)", 200, TWO_LEVA_RADIUS_PX, coins2[1].crop))
    return refs


def _make_reference(name, value, radius, crop):
    kp, des = compute_features(crop)
    if des is None or len(kp) < 5:
        raise RuntimeError(f"Твърде малко ключови точки за еталона {name}")
    return Reference(name, value, float(radius), mean_saturation(crop), kp, des)


_bf = cv2.BFMatcher(cv2.NORM_L2)


def match_to_reference(kp_q, des_q, ref, ratio=0.75):
    if des_q is None or len(kp_q) < 3:
        return 0, 0.0
    pairs = _bf.knnMatch(des_q, ref.descriptors, k=2)
    good = [m for m, n in (p for p in pairs if len(p) == 2) if m.distance < ratio * n.distance]
    if len(good) < 4:
        return 0, 0.0
    src = np.float32([kp_q[m.queryIdx].pt for m in good])
    dst = np.float32([ref.keypoints[m.trainIdx].pt for m in good])
    M, inliers = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC,
                                             ransacReprojThreshold=6.0)
    if M is None:
        return 0, 0.0

    angle = -np.degrees(np.arctan2(M[1, 0], M[0, 0]))
    return int(inliers.sum()), float(angle)


@dataclass
class Match:
    name: str
    value: int
    inliers: int
    angle: float
    known: bool


def classify(coin, references, min_inliers=6, tie_ratio=0.7, scale=1.0):
    kp, des = compute_features(coin.crop)
    scores = [(*match_to_reference(kp, des, r), r) for r in references]
    best = max(s[0] for s in scores)
    if best < min_inliers:
        return Match("неразпозната", 0, best, 0.0, False)
    candidates = [s for s in scores if s[0] >= tie_ratio * best]
    sat = mean_saturation(coin.crop)

    def distance(s):
        ref = s[2]
        return abs(coin.radius / scale - ref.radius) / ref.radius + abs(sat - ref.saturation) / 60

    inl, angle, ref = min(candidates, key=distance)
    return Match(ref.name, ref.value, inl, angle, True)
