"""src/evaluate.py — thin entry point for retrieval evaluation.

Run from repo root:
    python -m src.evaluate
or from src/:
    python evaluate.py
"""
import os
import sys

# Make src/ importable even when run as `python src/evaluate.py`
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

try:
    from .eval_retrieval import main
except ImportError:
    from eval_retrieval import main

if __name__ == "__main__":
    main()