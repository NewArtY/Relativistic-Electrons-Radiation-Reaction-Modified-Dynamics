"""Shared helpers for the figure-generation scripts."""
from __future__ import annotations

import os
import sys

import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SRC = os.path.join(ROOT, "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)


def _coerce(obj):
    """Recursively turn numeric-looking strings (e.g. '1.0e4') into floats.

    PyYAML's 1.1 resolver does not treat exponents without a sign as floats.
    """
    if isinstance(obj, dict):
        return {k: _coerce(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_coerce(v) for v in obj]
    if isinstance(obj, str):
        try:
            return float(obj)
        except ValueError:
            return obj
    return obj


def load_params():
    with open(os.path.join(ROOT, "params.yaml"), "r", encoding="utf-8") as fh:
        return _coerce(yaml.safe_load(fh))


def _abs(root_rel: str) -> str:
    path = os.path.normpath(os.path.join(ROOT, root_rel))
    os.makedirs(path, exist_ok=True)
    return path


def data_dir(params):
    return _abs(params["output"]["data_dir"])


def fig_dir(params):
    return _abs(params["output"]["fig_dir"])


def tmp_dir(params):
    return _abs(params["output"]["tmp_dir"])


def save_csv(path, header, columns):
    """Write columns (list of 1-D arrays) to a CSV with a header row."""
    arr = np.column_stack(columns)
    np.savetxt(path, arr, delimiter=",", header=",".join(header),
               comments="", fmt="%.8g")
    print(f"  wrote {path}  ({arr.shape[0]} rows)")
