import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from detect_circles import load_image
from match import ROOT, build_references
from recognize import format_leva, recognize


def collect(scenes_dir, references):
    truth_total = found_total = detected_ok = correct = 0
    sum_ok = scenes = 0
    errors = Counter()
    angle_errors = []
    lines = []

    for png in sorted(Path(scenes_dir).glob("*.png")):
        truth = json.loads(png.with_suffix(".json").read_text(encoding="utf-8"))
        results, _ = recognize(load_image(png), references)
        scenes += 1
        truth_total += len(truth)
        found_total += len(results)

        value_of = {r.name: r.value for r in references}
        expected_sum = sum(value_of[t["name"]] for t in truth)
        got_sum = sum(m.value for _, m in results)
        sum_ok += expected_sum == got_sum

        used = set()
        scene_correct = 0
        for coin, m in results:
            d = [np.hypot(coin.x - t["x"], coin.y - t["y"]) for t in truth]
            j = int(np.argmin(d))
            if d[j] > truth[j]["r"] or j in used:
                continue
            used.add(j)
            detected_ok += 1
            if m.name == truth[j]["name"]:
                correct += 1
                scene_correct += 1

                diff = (m.angle + truth[j]["angle"] + 180) % 360 - 180
                angle_errors.append(abs(diff))
            else:
                errors[(truth[j]["name"], m.name)] += 1
        lines.append(f"{png.name:28s} монети={len(truth):2d} намерени={len(results):2d} "
                     f"верни={scene_correct:2d}  сума: очаквана {format_leva(expected_sum)}, "
                     f"получена {format_leva(got_sum)}")

    stats = dict(scenes=scenes, truth=truth_total, found=found_total, detected=detected_ok,
                 correct=correct, sums=sum_ok, angle_errors=angle_errors, errors=errors, lines=lines)
    return stats


def evaluate(scenes_dir=ROOT / "tests" / "scenes"):
    st = collect(scenes_dir, build_references())
    scenes, truth_total, found_total = st["scenes"], st["truth"], st["found"]
    detected_ok, correct, sum_ok = st["detected"], st["correct"], st["sums"]
    angle_errors, errors, lines = st["angle_errors"], st["errors"], st["lines"]
    report = ["ОЦЕНКА НА ТОЧНОСТТА (тестови сцени)", ""] + lines + [""]
    report += [
        f"Сцени: {scenes}",
        f"Монети в сцените: {truth_total}, намерени от програмата: {found_total}",
        f"Правилно открити монети (сегментиране): {detected_ok}/{truth_total} "
        f"({100 * detected_ok / truth_total:.1f}%)",
        f"Правилно разпознат номинал и страна: {correct}/{truth_total} "
        f"({100 * correct / truth_total:.1f}%)",
        f"Сцени с напълно вярна обща сума: {sum_ok}/{scenes}",
    ]
    if angle_errors:
        report.append(f"Грешка при определяне на ъгъла на завъртане: средно "
                      f"{np.mean(angle_errors):.1f}°, максимум {np.max(angle_errors):.1f}°")
    if errors:
        report += ["", "Грешки (истинска -> получена):"]
        report += [f"  {a} -> {b}: {n}" for (a, b), n in errors.most_common()]
    return "\n".join(report)


if __name__ == "__main__":
    scenes_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "tests" / "scenes"
    text = evaluate(scenes_dir)
    print(text)
    out = ROOT / "output"
    out.mkdir(exist_ok=True)
    (out / f"evaluation_{scenes_dir.name}.txt").write_text(text + "\n", encoding="utf-8")
