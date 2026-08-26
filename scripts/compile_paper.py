import subprocess
from pathlib import Path

template_dir = Path(r"D:\Paper\Continual Learning\continual_learning\Springer Conference templates")

res = subprocess.run(["pdflatex", "-interaction=nonstopmode", "Paper.tex"], cwd=template_dir, capture_output=True, text=True)

print("STDOUT:", res.stdout[-1500:])
print("STDERR:", res.stderr)
print("Return code:", res.returncode)
