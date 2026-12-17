# Разпознаване на монети

Python и OpenCV.

## Инсталация
    pip install -r requirements.txt

## Пускане
    python gui.py
    python demo.py
    python compare.py

## Всички команди
    python src/gui.py
    python src/recognize.py images/moneti_present_all.jpg
    python src/recognize.py images/moneti_present_all.jpg --px-per-mm 4.0
    python src/detect_circles.py images/moneti_2lv.jpg --min-radius 100 --max-radius 170 --min-dist 200
    python src/detect_circles.py images/moneti_present_all.jpg --min-radius 20 --max-radius 48 --min-dist 40
    python src/segment.py images/moneti_present_all.jpg
    python src/make_test_images.py
    python src/evaluate.py
    python src/compare_methods.py
