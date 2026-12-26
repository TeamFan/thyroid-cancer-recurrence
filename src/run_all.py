"""Run the complete analysis in order."""

import runpy
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
STEPS = ["eda.py", "statistical_tests.py", "conditional_tests.py", "feature_selection.py", "svm.py", "random_forest.py", "ann.py",
         "compare_models.py", "profiles.py", "paired.py"]

if __name__ == "__main__":
    sys.path.insert(0, str(HERE))
    for step in STEPS:
        print(f"\n=== {step} ===", flush=True)
        sys.argv = [step]
        runpy.run_path(str(HERE / step), run_name="__main__")
