"""Construieste kaggle_notebook.ipynb din solution.py (ruleaza dupa orice schimbare in solution.py)."""
import json

src = open("solution_Robert.py", encoding="utf-8").read()


def code(s):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": s.splitlines(keepends=True)}


def md(s):
    return {"cell_type": "markdown", "metadata": {}, "source": s.splitlines(keepends=True)}


cells = [
    md("# BloodMNIST - proba-hama\n"
       "Setari: **Accelerator = GPU T4 x2** (sau P100), **Internet = On**, date: competitia `proba-hama`.\n"
       "Rulare: **Save Version -> Save & Run All (Commit)**. Rezultatele apar in tab-ul Output.\n"),
    code("%%writefile solution.py\n" + src),
    code("!nvidia-smi\n!pip -q install timm\n!ls -R /kaggle/input | head -30"),
    md("## Antrenare (fiecare model scrie oof_*.npy si test_*.npy in /kaggle/working)"),
    code("!python solution.py --models smallcnn_28"),
    code("!python solution.py --models resnet50_96"),
    code("!python solution.py --models convnext_tiny_96"),
    code("!python solution.py --models effnet_b0_96"),
    md("## Ansamblu -> submission.csv, submission_mean.csv, submission_stack.csv"),
    code("!python solution.py --ensemble-only\n!head -5 /kaggle/working/submission.csv"),
]

nb = {"cells": cells, "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3",
                                                  "language": "python"},
                                   "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 5}
json.dump(nb, open("kaggle_notebook.ipynb", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print("scris kaggle_notebook.ipynb")
