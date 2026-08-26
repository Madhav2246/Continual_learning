import sys
from pathlib import Path

pdf_files = [
    Path(r"D:\Paper\Continual Learning\Feature_Anchoring_with_Replay_and_Knowledge_Distillation_for_Class_Incremental_Continual_Learning (1).pdf"),
    Path(r"D:\Paper\Continual Learning\Feature_Anchored_CL_current_figures_package__1_.pdf"),
    Path(r"D:\Paper\Continual Learning\Continual_Learning (1).pdf"),
    Path(r"D:\Paper\Continual Learning\Continual_LearningC.pdf"),
]

out_dir = Path(r"D:\Paper\Continual Learning\continual_learning")

for pdf_path in pdf_files:
    if not pdf_path.exists():
        continue
    out_file = out_dir / (pdf_path.stem + ".txt")
    print(f"Processing {pdf_path.name} -> {out_file.name}")
    text = ""
    try:
        import PyPDF2
        reader = PyPDF2.PdfReader(str(pdf_path))
        for idx, page in enumerate(reader.pages):
            text += f"\n--- PAGE {idx+1} ---\n" + (page.extract_text() or "")
    except Exception as e:
        text = f"Error with PyPDF2: {e}"
        try:
            import fitz
            doc = fitz.open(str(pdf_path))
            text = ""
            for idx, page in enumerate(doc):
                text += f"\n--- PAGE {idx+1} ---\n" + page.get_text()
        except Exception as e2:
            text += f"\nError with fitz: {e2}"
    out_file.write_text(text, encoding="utf-8")
    print(f"Saved {len(text)} chars to {out_file.name}")
