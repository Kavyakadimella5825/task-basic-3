"""plagcheck: a small, dependency-free plagiarism checker.

Pipeline: read -> normalize -> tokenize -> compare (cosine, containment, edit ratio)
-> score -> verdict -> sentence-level evidence.
"""

from .checker import Checker, Cutoffs, PairResult, Report
from .text import load_folder

__version__ = "2.0.0"
__all__ = ["Checker", "Cutoffs", "PairResult", "Report", "load_folder", "__version__"]
