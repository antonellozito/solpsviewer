"""The grid file b2fgmtry (version 3.2 and later) as numpy arrays, with
the topology section of 3.2.2 files (X-points, O-points, strike and
tangency points, target face lists). Index arrays keep the 1-based
numbers of the file; an array of n rows and 2 columns is (n, 2)."""

import re

import numpy as np

from ..tools.cellfiles import GeometryFile
from .find import path

# the arrays read, with their number of columns (fcQalf: columns 0 and 1)
COLUMNS = {"cvFcP": 2, "fcCv": 2, "fcVx": 2, "cvVxP": 2, "vxFcP": 2,
           "vxCvP": 2, "fsFcP": 2, "fcQalf": 2}
ARRAYS = ("cvFcP", "cvFc", "fcCv", "fcVx", "cvVxP", "cvVx", "vxFcP", "vxFc",
          "vxCvP", "vxCv", "cvFt", "fsFcP", "fsFc", "fcReg", "cvReg", "ftReg",
          "fcLbl", "cvX", "cvY", "fcS", "fcHt", "fcQalf", "vxX", "vxY",
          "vxFpsi", "fsPsi")
SIZES = ("nCi", "nCg", "nCv", "nFc", "nVx", "nFs", "nFt", "isClassicalGrid")
_TOPOLOGY = re.compile(r"^\s+\*cf:\s+(.*)$")


class GridError(RuntimeError):
    pass


def version(folder):
    """The VERSION of b2fgmtry ('03.002.002'), or None without the file."""
    p = path(folder, "b2fgmtry")
    if p is None:
        return None
    with open(p, errors="replace") as f:
        first = f.readline()
    return first[7:17].strip() if first.startswith("VERSION") else ""


def read(folder):
    """dict of the sizes, arrays and topology of the b2fgmtry of folder."""
    p = path(folder, "b2fgmtry")
    if p is None:
        raise GridError("no b2fgmtry")
    f = GeometryFile(p)
    out = {n: f.scalar(n) for n in SIZES}
    for name in ARRAYS:
        a = f.get(name)
        if a is None:
            raise GridError("b2fgmtry without %s" % name)
        k = COLUMNS.get(name, 1)
        out[name] = a if k == 1 else a.reshape(k, -1).T
    if out["isClassicalGrid"] == 1:
        out["nx"], out["ny"] = f.scalar("nx"), f.scalar("ny")
        shape = (out["nx"] + 2, out["ny"] + 2)
        for name in ("imapCv", "imapFcx", "imapFcy", "imapVx"):
            out[name] = f.get(name).reshape(shape, order="F")
    else:
        out["nx"] = out["ny"] = -1
    out["_file"] = f                       # the other arrays, on demand
    out["topology"] = None
    if "topoflag" in f:
        counts = f.get("nX")
        out["topology"] = _topology(p, f.scalar("topoflag"),
                                    f.scalar("GEOMETRY_ID"),
                                    [int(c) for c in
                                     (f.get(n)[0] for n in
                                      ("nX", "nO", "nS", "nT", "nDiv",
                                       "nDivFc"))]
                                    if counts is not None else None,
                                    f.get("divFc"))
    return out


def _topology(p, topoflag, geometry_id, counts, div_fc):
    """The topology section (read_mapping of 3.2.2): rows of the five
    tables after their ' *cf:' lines."""
    nxpt, nopt, nstr, ntgc, ndiv, _ = counts
    tables, current = [], None
    with open(p, errors="replace") as f:
        for line in f:
            if line.startswith("*cf:"):
                if tables:
                    break
                continue
            m = _TOPOLOGY.match(line)
            if m:
                current = []
                tables.append(current)
            elif current is not None and line.strip():
                current.append([int(w) for w in line.split()])
    if len(tables) != 5:
        raise GridError("b2fgmtry: topology section incomplete")
    xpt, opt, strikes, tangencies, divp = tables
    rows = lambda t, n, k: np.array(t[:n], int).reshape(n, k)
    xpt, opt = rows(xpt, nxpt, 3), rows(opt, nopt, 1)
    strikes, tangencies = rows(strikes, nstr, 4), rows(tangencies, ntgc, 3)
    divp = rows(divp, ndiv, 2)
    return dict(topoID=topoflag, geometryID=geometry_id,
                Xpt=xpt[:, 0], isPrimaryXpt=xpt[:, 1], XptFsID=xpt[:, 2],
                Opt=opt[:, 0], strVx=strikes[:, 0], strXpt=strikes[:, 1],
                strDiv=strikes[:, 2], tgVx=tangencies[:, 0],
                tgDiv=tangencies[:, 1], divFcP=divp,
                divFc=np.asarray(div_fc if div_fc is not None else [], int))
