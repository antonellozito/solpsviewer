"""b2time.nc and b2tallies.nc of a structured run (3.0, 3.1) in the
layout of 3.2, as B2.5 converts them (b2us):
- b2tallies.nc: the regions of the poloidal (xreg) and of the radial
  (yreg) face fluxes become one list of face regions (freg): region 0
  without values, the x regions, then the y regions (fnaxreg and fnayreg
  become fnareg, ...);
- b2time.nc: the traces as they are, the integrated poloidal fluxes of
  the targets (fnixip, ..., fetxap) with the outward sign of the target;
  the profiles along a target on the target faces of the converted grid
  (mesh.messages.target_faces: faces, outward signs, cells, distance
  along the target, areas), its fluxes with the outward sign of each
  face; the midplane profiles on the cells of their column (jxa, jxi of
  the file) in the order of increasing R, with the separatrix position.
Variables of other layouts stay as the file holds them. Variables 3.2
writes that a structured file has no data for (b2time.nc: ktsepi,
ktsepm, ktsepa) are left out."""

import os

import numpy as np

from .netcdf_view import Dim, Var, View, same

# target profiles: name in the variables, dimension, name in the areas
TARGETS = {"l": ("nybl", "L"), "tl": ("nytl", "TL"), "tr": ("nytr", "TR"),
           "r": ("nybr", "R")}
# midplane profiles: dimension, column, name of the separatrix position
MIDPLANES = {"i": ("nyi", "jxi", "icsepimp"), "a": ("nya", "jxa",
                                                    "icsepomp")}
# the fluxes of the target profiles (name before 3d)
TARGET_FLUXES = ("fn", "fe", "fi", "fc", "fl", "fo", "ft")
# the integrated poloidal fluxes of the targets (+ ip: first target,
# + ap: last target)
TARGET_TOTALS = ("fnix", "feex", "feix", "fchx", "fetx")
WHERE = {"l": "Western edge", "r": "Eastern edge", "tl": "top Western",
         "tr": "top Eastern", "i": "inboard midplane",
         "a": "outboard midplane"}
_MESHES = {}


def view(ds, path):
    """The Dataset ds of path, or a View of it in the layout of 3.2 when
    it is the b2tallies.nc or b2time.nc of a structured run (b2time.nc
    with the grid of the run in the folder of path)."""
    d = ds.dimensions
    if "xreg" in d and "yreg" in d and "freg" not in d:
        return tallies(ds)
    if "nx" in d and "ny" in d and "nCv" not in d and \
            "timesa" in ds.variables:
        lay = Layout(os.path.dirname(os.path.abspath(path)), ds)
        return b2time(ds, lay) if lay.places else ds
    return ds


def _dims(ds, drop=()):
    return [Dim(n, len(d), d.isunlimited()) for n, d in
            ds.dimensions.items() if n not in drop]


# ---------------------------------------------------------------- tallies
def tallies(ds):
    """View of a structured b2tallies.nc with face regions freg."""
    nx, ny = len(ds.dimensions["xreg"]), len(ds.dimensions["yreg"])
    nf = nx + ny - 1
    v = ds.variables
    out = []
    for name, var in v.items():
        base = name[:-4]
        if name.endswith(("xreg", "yreg")) and \
                var.dimensions[-1:] == (name[-4:],):
            x, y = v.get(base + "xreg"), v.get(base + "yreg")
            if x is not None and y is not None and \
                    x.dimensions[:-1] == y.dimensions[:-1]:
                if name.endswith("xreg"):
                    attrs = {k: x.getncattr(k) for k in x.ncattrs()}
                    attrs["long_name"] = base + "reg"
                    out.append(Var(base + "reg", x.dimensions[:-1] +
                                   ("freg",), x.shape[:-1] + (nf,), attrs,
                                   lambda x=x, y=y: _join(x, y)))
                continue
        out.append(same(var))
    return View(ds, _dims(ds, ("xreg", "yreg")) + [Dim("freg", nf)], out)


def _join(x, y):
    """Face regions: 0, the x regions, the y regions (each without its
    region 0)."""
    a, b = np.asarray(x[:], np.float64), np.asarray(y[:], np.float64)
    return np.concatenate((np.zeros(a.shape[:-1] + (1,)), a[..., 1:],
                           b[..., 1:]), axis=-1)


# ---------------------------------------------------------------- b2time
def _mesh(folder):
    """The converted grid of the run in folder (mesh.derive), kept."""
    from ..mesh import derive
    from .find import path
    p = path(folder, "b2fgmtry")
    key = (os.path.realpath(p), os.path.getmtime(p)) if p else None
    if key not in _MESHES:
        _MESHES.clear()
        _MESHES[key] = derive.load(folder)
    return _MESHES[key]


class Place:
    """The entries of a profile on the converted grid: rows (iy of each
    entry), sign (of the fluxes, None for none) and the lists 3.2 writes
    {name: (dimension or None, values)}."""

    def __init__(self, dim, rows, sign, lists):
        self.dim, self.rows, self.sign, self.lists = dim, rows, sign, lists


class Layout:
    """The places of the profiles of a structured b2time.nc ds on the
    converted grid of the run in folder ({letter: Place}, none when the
    grid cannot be read), the outward signs of the first and of the last
    target (sign_ip, sign_ap)."""

    def __init__(self, folder, ds):
        from ..mesh.messages import target_faces
        from .geometry import GridError
        from .inputs import B2mn
        self.places, self.sign_ip, self.sign_ap = {}, 1.0, 1.0
        try:
            m = _mesh(folder)
        except (OSError, ValueError, GridError):
            return
        if not m.structured:
            return
        self.ny = m.ny
        for letter, (dim, col, sep) in MIDPLANES.items():
            if dim in ds.dimensions and col in ds.variables:
                self._midplane(m, letter, dim, ds[col], sep)
        offset = B2mn(folder).get_int("b2mwti_target_offset", 1)
        f = target_faces(m, offset).fields
        row = np.full(m.nFc + 1, -99)          # iy of each x-face
        ix, iy = np.nonzero(m.imapFcx > 0)
        row[m.imapFcx[ix, iy]] = iy - 1
        k, signs = 0, []
        for name, n in zip(f["names"], np.ravel(f["nf"])):
            part = slice(k, k + int(n))
            k += int(n)
            face = np.asarray(f["face"][part], int)
            sign = np.asarray(f["orient"][part], float)
            zero = sign == 0.0       # by the cell on the plasma side
            sign[zero] = np.where(m.fcCv[face[zero] - 1, 0] <= m.nCi,
                                  1.0, -1.0)
            signs.append(sign[0] if len(sign) else 1.0)
            name = str(name).strip()
            if name not in TARGETS or not len(face) or \
                    row[face].min() < 0:
                continue
            dim, up = TARGETS[name]
            self.places[name] = Place(dim, row[face], sign, {
                "fclist" + name: (dim, face),
                "cvlist" + name: (dim, f["cv"][part]),
                "cnlist" + name: (dim, f["cn"][part]),
                "ds" + name: (dim, f["ds"][part]),
                "ds%sT" % up: (dim, f["dst"][part]),
                "ds%sP" % up: (dim, f["dsp"][part])})
        if signs:
            self.sign_ip = signs[0]
        if len(signs) >= 2:
            self.sign_ap = signs[-1]

    def _midplane(self, m, letter, dim, col, sep):
        """The cells of column col from the bottom guard cell up, in the
        order of increasing R; the separatrix position: the place after
        the first cell with a face on a separatrix."""
        jx = int(np.rint(float(np.asarray(col[...]).ravel()[0])))
        if not -1 <= jx <= m.nx:
            return
        cells = np.asarray(m.imapCv[jx + 1, :], int)
        rows = np.flatnonzero(cells > 0) - 1
        cv = cells[cells > 0]
        if not len(cv):
            return
        if m.cvX[cv[0] - 1] > m.cvX[cv[-1] - 1]:
            rows, cv = rows[::-1], cv[::-1]
        seps = [s for s in (m.iFssep, getattr(m, "iFssep2", 0)) if s]
        icsep = 0
        for j, c in enumerate(cv, 1):
            p0, nf = m.cvFcP[c - 1]
            if np.isin(m.fcFs[m.cvFc[p0 - 1:p0 - 1 + nf] - 1], seps).any():
                icsep = j + 1
                break
        self.places[letter] = Place(dim, rows, None, {
            sep: (None, np.array([icsep])),
            "cvlist" + letter: (dim, cv)})


def b2time(ds, lay):
    """View of a structured b2time.nc on the places of lay (a place
    whose profiles hold other rows than iy = -1 ... ny or 0 ... ny - 1 is
    left as the file holds it)."""
    places = {}
    for letter, p in lay.places.items():
        nin = len(ds.dimensions[p.dim])
        iy0 = -1 if nin == lay.ny + 2 else 0 if nin == lay.ny else None
        if iy0 is not None and 0 <= (p.rows - iy0).min() and \
                (p.rows - iy0).max() < nin:
            places[p.dim] = (p, p.rows - iy0)
    dims = _dims(ds)
    for d in dims:
        if d.name in places:
            d.size = len(places[d.name][1])
    out = []
    for name, var in ds.variables.items():
        attrs = {k: var.getncattr(k) for k in var.ncattrs()}
        if var.ndim and var.dimensions[-1] in places:
            p, index = places[var.dimensions[-1]]
            if name in p.lists:         # the lists of 3.2 replace them
                continue
            flux = p.sign is not None and name[2:4] == "3d" and \
                name[:2] in TARGET_FLUXES
            if flux:
                attrs.pop("scale", None)    # the outward sign applied
            out.append(Var(name, var.dimensions, var.shape[:-1] +
                           (len(index),), attrs,
                           lambda v=var, i=index, s=p.sign if flux
                           else None: _profile(v, i, s)))
            continue
        sign = 1.0
        if len(name) == 6 and name[:4] in TARGET_TOTALS and \
                var.dimensions[:1] == ("time",):
            sign = {"ip": lay.sign_ip, "ap": lay.sign_ap}.get(name[4:],
                                                              1.0)
        out.append(same(var) if sign == 1.0 else Var(
            name, var.dimensions, var.shape, attrs,
            lambda v=var, s=sign: s * np.asarray(v[:], np.float64)))
    for p, _ in places.values():
        for name, (dim, values) in p.lists.items():
            a = np.asarray(values, np.float64)
            a = a if dim else a.reshape(())
            out.append(Var(name, (dim,) if dim else (), a.shape,
                           {"long_name": _long(name)}, lambda a=a: a))
    return View(ds, dims, out)


def _profile(var, index, sign):
    a = np.asarray(var[:], np.float64)[..., index]
    return a if sign is None else a * sign


def _long(name):
    """The long name 3.2 gives a list."""
    if name.startswith("icsep"):
        letter = "i" if name[5] == "i" else "a"
    elif name.startswith("ds"):
        letter = name[2:-1].lower() if name[-1] in "TP" else name[2:]
    else:
        letter = name[6:]
    where = WHERE.get(letter, letter)
    if name.startswith("icsep"):
        return "volume index, %s separatrix" % where
    kind = {"fc": "cell faces list", "cv": "volumes list" if letter in
            MIDPLANES else "control volumes list",
            "cn": "neutrals control volumes list"}.get(name[:2])
    if kind:
        return "%s, %s" % (kind, where)
    return {"T": "target areas, ", "P": "poloidal contact areas, "}.get(
        name[-1], "radial coordinate, ") + where
