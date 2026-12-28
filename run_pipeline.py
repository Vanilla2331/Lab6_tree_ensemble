import subprocess
import sys

scripts = [
    "01_data_processing.py",
    "02_decision_tree.py",
    "03_ensembles_comparison.py",
]

for script in scripts:
    print(f"\n=== Запуск {script} ===")
    result = subprocess.run([sys.executable, script])
    if result.returncode != 0:
        sys.exit(result.returncode)