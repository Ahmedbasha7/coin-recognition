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
    size = int(round(coin_img.shape[0] * scale))
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
    scaled = cv2.resize(coin_img, (size, size), interpolation=interp)
    M = cv2.getRotationMatrix2D((size / 2, size / 2), angle, 1.0)
    rotated = cv2.warpAffine(scaled, M, (size, size), flags=cv2.INTER_CUBIC,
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


def make_scene(sources, rng, bg_color, n_coins, size=(420, 640), hard=False, extreme=False):
    h, w = size
    scene_scale = rng.uniform(0.7, 1.4) if extreme else rng.uniform(0.8, 1.25) if hard else 1.0
    canvas = np.full((h, w, 3), bg_color, np.uint8)
    placed, truth = [], []
    attempts = 0
    while len(placed) < n_coins and attempts < 500:
        attempts += 1
        name, r, img = sources[rng.integers(len(sources))]
        scale = scene_scale * rng.uniform(0.98, 1.02)
        rr = r * scale
        cx = rng.uniform(rr + 15, w - rr - 15)
        cy = rng.uniform(rr + 15, h - rr - 15)
        if any((cx - px) ** 2 + (cy - py) ** 2 < (rr + pr + 8) ** 2 for px, py, pr in placed):
            continue
        angle = float(rng.uniform(0, 360))
        paste_coin(canvas, img, r, cx, cy, angle, scale)
        placed.append((cx, cy, rr))
        truth.append({"name": name, "x": cx, "y": cy, "r": rr, "angle": angle})

    if extreme:
        kernel = np.zeros((9, 9), np.float32)
        kernel[4, :] = 1.0 / 9
        M = cv2.getRotationMatrix2D((4, 4), float(rng.uniform(0, 180)), 1.0)
        canvas = cv2.filter2D(canvas, -1, cv2.warpAffine(kernel, M, (9, 9)))
        small = cv2.resize(canvas, None, fx=0.7, fy=0.7, interpolation=cv2.INTER_AREA)
        canvas = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
        gx = np.linspace(rng.uniform(0.7, 1.0), rng.uniform(1.0, 1.2), w)[None, :, None]
        canvas = np.clip(canvas.astype(float) * gx, 0, 255).astype(np.uint8)
        noise, quality = 16, 35
    elif hard:
        canvas = cv2.GaussianBlur(canvas, (5, 5), 0)
        noise, quality = 10, 50
    else:
        canvas = cv2.GaussianBlur(canvas, (3, 3), 0)
        noise, quality = 3, None
    brightness = rng.uniform(0.75, 1.1) if hard or extreme else rng.uniform(0.92, 1.05)
    canvas = np.clip(canvas.astype(float) * brightness
                     + rng.normal(0, noise, canvas.shape), 0, 255).astype(np.uint8)
    if quality:
        _, buf = cv2.imencode(".jpg", canvas, [cv2.IMWRITE_JPEG_QUALITY, quality])
        canvas = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    return canvas, truth


def main():
    parser = argparse.ArgumentParser(description="Генериране на тестови сцени с монети")
    parser.add_argument("--count", type=int, default=12)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--extreme", action="store_true")
    parser.add_argument("--hard", action="store_true",
                        help="по-трудни сцени: повече шум, размазване, JPEG, по-голяма промяна на мащаба")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    if args.out is None:
        name = "scenes_extreme" if args.extreme else "scenes_hard" if args.hard else "scenes"
        args.out = str(ROOT / "tests" / name)

    rng = np.random.default_rng(args.seed)
    sources = coin_sources()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    bg_names = list(BACKGROUNDS)
    for i in range(args.count):
        bg = bg_names[i % len(bg_names)]
        scene, truth = make_scene(sources, rng, BACKGROUNDS[bg], int(rng.integers(5, 10)), hard=args.hard, extreme=args.extreme)
        stem = f"scene_{i + 1:02d}_{bg}"
        cv2.imwrite(str(out / f"{stem}.png"), scene)
        (out / f"{stem}.json").write_text(json.dumps(truth, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"{stem}: {len(truth)} монети")
    print(f"Записани в: {out}")


if __name__ == "__main__":
    main()
