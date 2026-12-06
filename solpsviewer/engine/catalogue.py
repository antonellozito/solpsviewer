"""The catalogue of quantities, functions, parameters and constants (the
CATALOG message of b2plot: its help tables), kept as data."""

import json
import os

PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                    "catalogue.json")


def categories():
    """[(category, [(name, description, dim)])] in b2plot's order."""
    with open(PATH) as f:
        data = json.load(f)
    return [(name, [tuple(e) for e in entries]) for name, entries in data]
