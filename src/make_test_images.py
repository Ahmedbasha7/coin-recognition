import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from detect_circles import load_image
from segment import CROP_SIZE, segment_coins
from match import ROOT, TWO_LEVA_RADIUS_PX, _ROW

BACKGROUNDS = {
    "white": (255, 255, 255),
    "cream": (226, 244, 251),
    "lightgray": (225, 225, 225),
    "beige": (200, 215, 225),
}


def coin_sources():
    sources = []
    present = segment_coins(load_image(ROOT / "images" / "moneti_present_all.jpg"))
    for i, (label, _) in enumerate(_ROW):
        sources.append((f"{label} (лице)", present[i]))
        sources.append((f"{label} (гръб)", present[i + 7]))
    two = segment_coins(load_image(ROOT / "images" / "moneti_2lv.jpg"))
    sources.append(("2 лв. (гръб)", two[0]))
    sources.append(("2 лв. (лице)", two[1]))

    out = []
    for name, coin in sources:
        target_r = TWO_LEVA_RADIUS_PX if name.startswith("2 лв") else coin.radius

        disk_r = coin.radius / (coin.radius + 4) * (CROP_SIZE / 2)
        scale = target_r / disk_r
        size = int(round(CROP_SIZE * scale))
        img = cv2.resize(coin.crop, (size, size), interpolation=cv2.INTER_AREA)
        out.append((name, target_r, img))
    return out


def paste_coin(canvas, coin_img, target_r, cx, cy, angle, scale):
    size = coin_img.shape[0]
    M = cv2.getRotationMatrix2D((size / 2, size / 2), angle, scale)
    rotated = cv2.warpAffine(coin_img, M, (size, size), flags=cv2.INTER_CUBIC,
                             borderValue=(128, 128, 128))
    r = target_r * scale
    yy, xx = np.mgrid[0:size, 0:size]
    dist = np.sqrt((xx - size / 2) ** 2 + (yy - size / 2) ** 2)
    alpha = np.clip(r + 0.5 - dist, 0, 1)[..., None]

    h, w = canvas.shape[:2]
    x0, y0 = int(round(cx - size / 2)), int(round(cy - size / 2))

    shadow = np.clip(r + 2.5 - np.sqrt((xx - size / 2 - 2) ** 2 + (yy - size / 2 - 2) ** 2), 0, 1)[..., None] * 0.25
    for a, layer in ((shadow, np.zeros_like(rotated, dtype=float)), (alpha, rotated.astype(float))):
        xs0, ys0 = max(x0, 0), max(y0, 0)
        xs1, ys1 = min(x0 + size, w), min(y0 + size, h)
        if xs1 <= xs0 or ys1 <= ys0:
            continue
        roi = canvas[ys0:ys1, xs0:xs1].astype(float)
        sub = layer[ys0 - y0:ys1 - y0, xs0 - x0:xs1 - x0]
        asub = a[ys0 - y0:ys1 - y0, xs0 - x0:xs1 - x0]
        canvas[ys0:ys1, xs0:xs1] = (roi * (1 - asub) + sub * asub).astype(np.uint8)


def make_scene(sources, rng, bg_color, n_coins, size=(420, 640), hard=False):
    h, w = size
    canvas = np.full((h, w, 3), bg_color, np.uint8)
    placed, truth = [], []
    attempts = 0
    while len(placed) < n_coins and attempts < 500:
        attempts += 1
        name, r, img = sources[rng.integers(len(sources))]
        scale = rng.uniform(0.92, 1.08) if hard else rng.uniform(0.97, 1.03)
        rr = r * scale
        cx = rng.uniform(rr + 15, w - rr - 15)
        cy = rng.uniform(rr + 15, h - rr - 15)
        if any((cx - px) ** 2 + (cy - py) ** 2 < (rr + pr + 8) ** 2 for px, py, pr in placed):
            continue
        angle = float(rng.uniform(0, 360))
        paste_coin(canvas, img, r, cx, cy, angle, scale)
        placed.append((cx, cy, rr))
        truth.append({"name": name, "x": cx, "y": cy, "r": rr, "angle": angle})

    blur = (5, 5) if hard else (3, 3)
    canvas = cv2.GaussianBlur(canvas, blur, 0)
    brightness = rng.uniform(0.75, 1.1) if hard else rng.uniform(0.92, 1.05)
    noise = 10 if hard else 3
    canvas = np.clip(canvas.astype(float) * brightness
                     + rng.normal(0, noise, canvas.shape), 0, 255).astype(np.uint8)
    if hard:
        _, buf = cv2.imencode(".jpg", canvas, [cv2.IMWRITE_JPEG_QUALITY, 50])
        canvas = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    return canvas, truth


def main():
    parser = argparse.ArgumentParser(description="Генериране на тестови сцени с монети")
    parser.add_argument("--count", type=int, default=12)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--hard", action="store_true",
                        help="по-трудни сцени: повече шум, размазване, JPEG, по-голяма промяна на мащаба")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    if args.out is None:
        args.out = str(ROOT / "tests" / ("scenes_hard" if args.hard else "scenes"))

    rng = np.random.default_rng(args.seed)
    sources = coin_sources()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    bg_names = list(BACKGROUNDS)
    for i in range(args.count):
        bg = bg_names[i % len(bg_names)]
        scene, truth = make_scene(sources, rng, BACKGROUNDS[bg], int(rng.integers(5, 10)), hard=args.hard)
        stem = f"scene_{i + 1:02d}_{bg}"
        cv2.imwrite(str(out / f"{stem}.png"), scene)
        (out / f"{stem}.json").write_text(json.dumps(truth, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"{stem}: {len(truth)} монети")
    print(f"Записани в: {out}")


if __name__ == "__main__":
    main()
