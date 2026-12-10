"""Build and execute FinalProject_YourGroupNameHere.ipynb from the report modules.

Usage: python report/build.py
"""
import os
import sys

import nbformat
from nbconvert.preprocessors import ExecutePreprocessor

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "report"))

import code as C  # noqa: E402
import text_method as M  # noqa: E402
import text_results as T  # noqa: E402
import text_static as S  # noqa: E402

md, cc = nbformat.v4.new_markdown_cell, nbformat.v4.new_code_cell
cells = [
    md(T.TITLE), md(T.ABSTRACT), md(S.BACKGROUND), md(S.PROBLEM),
    md(M.DATA_1), cc(C.SETUP), cc(C.DATA), md(M.DATA_2),
    md(M.SOLUTION), md(M.METRICS),
    md(T.RESULTS_INTRO),
    md(T.SEC1), cc(C.NETWORK), md(T.SEC1_AFTER),
    md(T.SEC2), cc(C.FOLLOWUP), md(T.SEC2_AFTER),
    md(T.SEC3), cc(C.RL), md(T.SEC3_AFTER),
    md(T.SEC4), cc(C.SWEEPS), md(T.SEC4_AFTER),
    md(T.SEC5), cc(C.TOURNAMENT), md(T.SEC5_AFTER),
    md(T.DISCUSSION), md(S.ETHICS), md(T.CONCLUSION), md(S.FOOTNOTES),
]
nb = nbformat.v4.new_notebook(cells=cells)
nb.metadata = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
               "language_info": {"name": "python"}}
ExecutePreprocessor(timeout=600, kernel_name="python3").preprocess(nb, {"metadata": {"path": ROOT}})
nbformat.write(nb, os.path.join(ROOT, "FinalProject_YourGroupNameHere.ipynb"))
print("wrote notebook")
