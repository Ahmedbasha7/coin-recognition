import os
import runpy
import sys

root = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(root, "src"))
runpy.run_path(os.path.join(root, "src", "compare_methods.py"), run_name="__main__")
