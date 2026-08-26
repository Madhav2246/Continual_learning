import subprocess
from pathlib import Path

script = Path(r"D:\Paper\Continual Learning\continual_learning\scripts\parse_all_metrics.py")
py_exe = Path(r"D:\Paper\Continual Learning\continual_learning\venv\Scripts\python.exe")

res = subprocess.run([str(py_exe), str(script)], capture_output=True, text=True)
print("STDOUT:", res.stdout)
print("STDERR:", res.stderr)
