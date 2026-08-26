import re
from pathlib import Path

def wrap_tables_in_file(file_path):
    with open(file_path, 'r', encoding='utf-8') as f:
        content = f.read()

    # Pattern to match a table environment with tabcolsep and tabular
    # We want to replace \begin{tabular}... \end{tabular} with \resizebox{\textwidth}{!}{\begin{tabular}...\end{tabular}}
    
    def replace_table(match):
        table_full = match.group(0)
        # If already wrapped in resizebox, return as is
        if '\\resizebox' in table_full:
            return table_full
        
        # Replace \begin{tabular} with \resizebox{\textwidth}{!}{\begin{tabular}
        # and \end{tabular} with \end{tabular}}
        updated_table = re.sub(r'(\\begin\{tabular\}(\[[^\]]*\])?\{[^\}]+\})', r'\\resizebox{\\textwidth}{!}{\1', table_full)
        updated_table = re.sub(r'(\\end\{tabular\})', r'\1}', updated_table)
        return updated_table

    # Find all table environments
    pattern = re.compile(r'\\begin\{table\}[^]*?\\end\{table\}', re.DOTALL)
    new_content = re.sub(pattern, replace_table, content)

    with open(file_path, 'w', encoding='utf-8') as f:
        f.write(new_content)
    print(f"Updated {file_path}")

wrap_tables_in_file(r"D:\Paper\Continual Learning\continual_learning\Springer Conference templates\Paper.tex")
wrap_tables_in_file(r"D:\Paper\Continual Learning\continual_learning\paper.tex")
