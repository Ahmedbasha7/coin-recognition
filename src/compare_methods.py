import subprocess
import sys
import time
from pathlib import Path

import match
from evaluate import collect
from match import METHODS, ROOT, build_references

SETS = (("нормални", "scenes"), ("средни", "scenes_hard"), ("екстремни", "scenes_extreme"))


def main():
    methods = sys.argv[1:] or METHODS
    maker = str(ROOT / "src" / "make_test_images.py")
    for flag, folder in ((None, "scenes"), ("--hard", "scenes_hard"), ("--extreme", "scenes_extreme")):
        if not any((ROOT / "tests" / folder).glob("*.png")):
            subprocess.run([sys.executable, maker] + ([flag] if flag else []), check=True,
                           stdout=subprocess.DEVNULL)
    rows = []
    for name in methods:
        try:
            match.set_method(name)
        except RuntimeError as exc:
            print(exc, flush=True)
            continue
        t0 = time.perf_counter()
        references = build_references()
        build_time = time.perf_counter() - t0
        row = {"method": name, "build": build_time}
        for label, folder in SETS:
            path = ROOT / "tests" / folder
            t0 = time.perf_counter()
            st = collect(path, references)
            elapsed = time.perf_counter() - t0
            row[label] = (st["correct"], st["truth"], st["sums"], st["scenes"],
                          1000 * elapsed / st["scenes"])
        rows.append(row)
        print(name, row, flush=True)

    lines = ["СРАВНЕНИЕ НА МЕТОДИТЕ ЗА ХАРАКТЕРИСТИКИ", ""]
    header = f"{'метод':8s} {'еталони,s':>9s}"
    for label, _ in SETS:
        header += f" | {label:>9s}: верни монети, точна сума, ms/сцена"
    lines.append(header)
    for r in rows:
        line = f"{r['method']:8s} {r['build']:9.2f}"
        for label, _ in SETS:
            c, t, s, n, ms = r[label]
            line += f" | {c:3d}/{t:<3d} ({100 * c / t:5.1f}%)  {s:2d}/{n:<2d}  {ms:7.0f}"
        lines.append(line)
    text = "\n".join(lines)
    print(text)
    out = ROOT / "output"
    out.mkdir(exist_ok=True)
    (out / "compare_methods.txt").write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
