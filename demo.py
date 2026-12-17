import os
import runpy
import sys

root = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(root, "src"))
sys.argv = [sys.argv[0], os.path.join(root, "images", "moneti_present_all.jpg")] + sys.argv[1:]
runpy.run_path(os.path.join(root, "src", "recognize.py"), run_name="__main__")
