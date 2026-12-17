from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from segment import CROP_SIZE, segment_coins
from detect_circles import load_image

ROOT = Path(__file__).resolve().parent.parent


DIAMETER_MM = {1: 16.0, 2: 18.0, 5: 20.0, 10: 18.5, 20: 20.5, 50: 22.5, 100: 24.5, 200: 26.5}
PX_PER_MM = 4.0
TWO_LEVA_RADIUS_PX = DIAMETER_MM[200] / 2 * PX_PER_MM

_clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))

METHODS = ("SIFT", "ORB", "AKAZE", "BRISK")
_detector = cv2.SIFT_create(nfeatures=0, contrastThreshold=0.02)
_bf = cv2.BFMatcher(cv2.NORM_L2)


def _create(name, **kwargs):
    factory = getattr(cv2, name + "_create", None)
    if factory is None:
        holder = getattr(cv2, "xfeatures2d_" + name, None)
        if holder is None:
            raise RuntimeError(f"{name} не е наличен в тази версия на OpenCV ({cv2.__version__})")
        factory = holder.create
    return factory(**kwargs)


def set_method(name):
    global _detector, _bf
    name = name.upper()
    if name == "SIFT":
        _detector = cv2.SIFT_create(nfeatures=0, contrastThreshold=0.02)
        _bf = cv2.BFMatcher(cv2.NORM_L2)
    elif name == "ORB":
        _detector = cv2.ORB_create(nfeatures=1500, fastThreshold=10)
        _bf = cv2.BFMatcher(cv2.NORM_HAMMING)
    elif name == "AKAZE":
        _detector = _create("AKAZE", threshold=0.0005)
        _bf = cv2.BFMatcher(cv2.NORM_HAMMING)
    elif name == "BRISK":
        _detector = _create("BRISK", thresh=20)
        _bf = cv2.BFMatcher(cv2.NORM_HAMMING)
    else:
        raise ValueError(name)


_mask = np.zeros((CROP_SIZE, CROP_SIZE), np.uint8)
cv2.circle(_mask, (CROP_SIZE // 2, CROP_SIZE // 2), int(CROP_SIZE / 2 * 0.95), 255, -1)


_inner_mask = np.zeros((CROP_SIZE, CROP_SIZE), np.uint8)
cv2.circle(_inner_mask, (CROP_SIZE // 2, CROP_SIZE // 2), int(CROP_SIZE / 2 * 0.8), 255, -1)


@dataclass
class Reference:
    name: str
    value: int
    saturation: float
    features: list


def mean_saturation(crop):
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    return float(hsv[..., 1][_inner_mask > 0].mean())


def compute_features(crop):
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    gray = _clahe.apply(gray)
    return _detector.detectAndCompute(gray, _mask)


_ROW = [("1 ст.", 1), ("2 ст.", 2), ("5 ст.", 5), ("10 ст.", 10),
        ("20 ст.", 20), ("50 ст.", 50), ("1 лв.", 100)]


def build_references(images_dir=ROOT / "images"):
    refs = []

    coins = segment_coins(load_image(images_dir / "moneti_present_all.jpg"))
    assert len(coins) == 14, f"очаквам 14 монети, намерени са {len(coins)}"
    for i, (label, value) in enumerate(_ROW):
        for coin, side in ((coins[i], "лице"), (coins[i + 7], "гръб")):
            refs.append(_make_reference(f"{label} ({side})", value, coin.crop))

    coins2 = segment_coins(load_image(images_dir / "moneti_2lv.jpg"))
    assert len(coins2) == 2, f"очаквам 2 монети, намерени са {len(coins2)}"
    refs.append(_make_reference("2 лв. (гръб)", 200, coins2[0].crop))
    refs.append(_make_reference("2 лв. (лице)", 200, coins2[1].crop))
    return refs


REFERENCE_BLURS = (0.0, 2.5)


def _make_reference(name, value, crop):
    features = []
    for sigma in REFERENCE_BLURS:
        variant = crop if sigma == 0 else cv2.GaussianBlur(crop, (0, 0), sigma)
        kp, des = compute_features(variant)
        if des is not None and len(kp) >= 5:
            features.append((kp, des))
    if not features:
        raise RuntimeError(f"Твърде малко ключови точки за еталона {name}")
    return Reference(name, value, mean_saturation(crop), features)


def match_features(kp_q, des_q, kp_r, des_r, ratio=0.75):
    pairs = _bf.knnMatch(des_q, des_r, k=2)
    good = [m for m, n in (p for p in pairs if len(p) == 2) if m.distance < ratio * n.distance]
    if len(good) < 4:
        return 0, 0.0
    src = np.float32([kp_q[m.queryIdx].pt for m in good])
    dst = np.float32([kp_r[m.trainIdx].pt for m in good])
    M, inliers = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC,
                                             ransacReprojThreshold=6.0)
    if M is None:
        return 0, 0.0
    angle = -np.degrees(np.arctan2(M[1, 0], M[0, 0]))
    return int(inliers.sum()), float(angle)


def match_to_reference(kp_q, des_q, ref):
    if des_q is None or len(kp_q) < 3:
        return 0, 0.0
    return max((match_features(kp_q, des_q, kp, des) for kp, des in ref.features),
               key=lambda r: r[0])


@dataclass
class Match:
    name: str
    value: int
    inliers: int
    angle: float
    known: bool


def score_coin(coin, references):
    kp, des = compute_features(coin.crop)
    return [(*match_to_reference(kp, des, r), r) for r in references]


def pick_candidates(scores, min_inliers, tie_ratio):
    best = max(s[0] for s in scores)
    if best < min_inliers:
        return best, []
    return best, [s for s in scores if s[0] >= tie_ratio * best]


def estimate_px_per_mm(coins, picks, min_inliers=10):
    estimates = []
    for coin, (best, candidates) in zip(coins, picks):
        if best >= min_inliers and len({c[2].value for c in candidates}) == 1:
            estimates.append(coin.radius / (DIAMETER_MM[candidates[0][2].value] / 2))
    return float(np.median(estimates)) if estimates else PX_PER_MM


def classify_all(coins, references, px_per_mm=None, min_inliers=6, tie_ratio=0.7):
    scored = [score_coin(c, references) for c in coins]
    picks = [pick_candidates(s, min_inliers, tie_ratio) for s in scored]
    scale = px_per_mm or estimate_px_per_mm(coins, picks)

    matches = []
    for coin, (best, candidates) in zip(coins, picks):
        if not candidates:
            matches.append(Match("неразпозната", 0, best, 0.0, False))
            continue
        sat = mean_saturation(coin.crop)

        def distance(c):
            expected = DIAMETER_MM[c[2].value] / 2 * scale
            return abs(coin.radius - expected) / expected + abs(sat - c[2].saturation) / 60

        inl, angle, ref = min(candidates, key=distance)
        matches.append(Match(ref.name, ref.value, inl, angle, True))
    return matches, scale
