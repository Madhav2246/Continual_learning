import shutil
from pathlib import Path

src_dir = Path(r"D:\Paper\Continual Learning\continual_learning\figures")
dst_dir1 = Path(r"D:\Paper\Continual Learning\continual_learning\Springer Conference templates\Figures")
dst_dir2 = Path(r"D:\Paper\Continual Learning\continual_learning\Springer Conference templates\figures")

dst_dir1.mkdir(exist_ok=True, parents=True)
dst_dir2.mkdir(exist_ok=True, parents=True)

for fig_file in src_dir.glob("*.png"):
    shutil.copy(fig_file, dst_dir1 / fig_file.name)
    shutil.copy(fig_file, dst_dir2 / fig_file.name)
    print(f"Copied {fig_file.name} to template Figures folders")

print("Figures synced successfully.")
