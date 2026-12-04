import argparse
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from detect_circles import load_image

CROP_SIZE = 256


@dataclass
class Coin:
    index: int
    x: int
    y: int
    radius: int
    crop: np.ndarray


def foreground_mask(image, diff_threshold=28):
    h, w = image.shape[:2]
    border = np.concatenate([image[0, :], image[-1, :], image[:, 0], image[:, -1]])
    bg = np.median(border, axis=0)
    diff = np.abs(image.astype(np.int16) - bg.astype(np.int16)).max(axis=2).astype(np.uint8)
    diff = cv2.GaussianBlur(diff, (3, 3), 0)
    _, mask = cv2.threshold(diff, diff_threshold, 255, cv2.THRESH_BINARY)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)


    filled = mask.copy()
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(filled, contours, -1, 255, thickness=cv2.FILLED)
    return filled


def find_coin_circles(image, mask, min_area=150):
    dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    max_r = float(dist.max())
    if max_r < 3:
        return []
    min_r = 0.4 * max_r

    ys, xs = np.where(dist >= min_r)
    order = np.argsort(-dist[ys, xs])
    circles = []
    for i in order:
        x, y, r = int(xs[i]), int(ys[i]), float(dist[ys[i], xs[i]])
        if np.pi * r * r < min_area:
            continue

        if any((x - cx) ** 2 + (y - cy) ** 2 < (0.9 * cr) ** 2 for cx, cy, cr in circles):
            continue
        circles.append((x, y, r))
    return [(x, y, int(round(r))) for x, y, r in circles]


def crop_coin(image, x, y, r, size=CROP_SIZE):
    pad = 4
    half = r + pad
    canvas = cv2.copyMakeBorder(image, half, half, half, half,
                                cv2.BORDER_CONSTANT, value=(128, 128, 128))
    cx, cy = x + half, y + half
    square = canvas[cy - half:cy + half, cx - half:cx + half].copy()

    yy, xx = np.mgrid[0:square.shape[0], 0:square.shape[1]]
    inside = (xx - half) ** 2 + (yy - half) ** 2 <= r ** 2
    square[~inside] = (128, 128, 128)
    return cv2.resize(square, (size, size), interpolation=cv2.INTER_CUBIC)


def segment_coins(image):
    mask = foreground_mask(image)
    circles = find_coin_circles(image, mask)

    if circles:
        row_h = np.median([c[2] for c in circles]) * 1.5
        circles.sort(key=lambda c: (round(c[1] / row_h), c[0]))
    return [Coin(i, x, y, r, crop_coin(image, x, y, r))
            for i, (x, y, r) in enumerate(circles, start=1)]


def main():
    parser = argparse.ArgumentParser(description="Сегментиране и изрязване на монети")
    parser.add_argument("image")
    parser.add_argument("--out", default="output/crops")
    args = parser.parse_args()

    image = load_image(args.image)
    coins = segment_coins(image)
    out = Path(args.out) / Path(args.image).stem
    out.mkdir(parents=True, exist_ok=True)

    print(f"Намерени монети: {len(coins)}")
    for c in coins:
        print(f"  {c.index}: център=({c.x}, {c.y}), радиус={c.radius}")
        cv2.imwrite(str(out / f"coin_{c.index:02d}.png"), c.crop)

    mask = foreground_mask(image)
    cv2.imwrite(str(out / "_mask.png"), mask)
    print(f"Резултатите са записани в: {out}")


if __name__ == "__main__":
    main()
