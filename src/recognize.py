import argparse
from pathlib import Path

import cv2

from detect_circles import load_image
from match import build_references, classify_all
from segment import segment_coins


def format_leva(stotinki):
    return f"{stotinki // 100}.{stotinki % 100:02d} лв."


def recognize(image, references, px_per_mm=None):
    coins = segment_coins(image)
    matches, scale = classify_all(coins, references, px_per_mm)
    return list(zip(coins, matches)), scale


def draw_results(image, results):
    out = image.copy()
    for coin, m in results:
        color = (0, 160, 0) if m.known else (0, 0, 255)
        cv2.circle(out, (coin.x, coin.y), coin.radius, color, 2)

        label = (f"{m.value}st" if m.value < 100 else f"{m.value // 100}lv") if m.known else "?"
        cv2.putText(out, label, (coin.x - coin.radius // 2, coin.y + 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1, cv2.LINE_AA)
    total = sum(m.value for _, m in results)
    cv2.putText(out, f"Obshto: {total / 100:.2f} lv", (8, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2, cv2.LINE_AA)
    return out


def main():
    parser = argparse.ArgumentParser(description="Разпознаване на монети")
    parser.add_argument("image")
    parser.add_argument("--out", default="output")
    parser.add_argument("--px-per-mm", type=float, default=None)
    args = parser.parse_args()

    image = load_image(args.image)
    results, scale = recognize(image, build_references(), args.px_per_mm)

    print(f"Намерени монети: {len(results)} (мащаб: {scale:.2f} px/mm)")
    for coin, m in results:
        if m.known:
            print(f"  {coin.index:2d}: {m.name:15s} ({m.value / 100:.2f} лв.)  "
                  f"съвпадения={m.inliers}, ъгъл={m.angle:.0f}°")
        else:
            print(f"  {coin.index:2d}: неразпозната (съвпадения={m.inliers})")
    total = sum(m.value for _, m in results)
    print(f"Обща сума: {format_leva(total)}")

    out_dir = Path(args.out)
    out_dir.mkdir(exist_ok=True)
    out_path = out_dir / f"{Path(args.image).stem}_recognized.png"
    cv2.imwrite(str(out_path), draw_results(image, results))
    print(f"Резултатът е записан в: {out_path}")


if __name__ == "__main__":
    main()
