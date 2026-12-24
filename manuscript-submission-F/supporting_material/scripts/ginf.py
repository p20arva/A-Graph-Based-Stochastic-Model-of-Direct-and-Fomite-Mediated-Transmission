"""Loads graph_inf_v16.1.py from the repository root (its file name is not importable directly)."""
import importlib.util, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
_spec = importlib.util.spec_from_file_location("graph_inf_v16_1", ROOT / "graph_inf_v16.1.py")
gi = importlib.util.module_from_spec(_spec)
sys.modules["graph_inf_v16_1"] = gi
_spec.loader.exec_module(gi)
