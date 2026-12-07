"""A netCDF file shown in another layout: a View answers as an open
netCDF4 Dataset does for reading (dimensions, variables, ds[name],
var[...], the attributes), its variables computed from those of the file
when read."""

import numpy as np


class Dim:
    def __init__(self, name, size, unlimited=False):
        self.name, self.size, self.unlimited = name, int(size), unlimited

    def __len__(self):
        return self.size

    def isunlimited(self):
        return self.unlimited


class Var:
    """A variable of a View: values() gives its whole array (read from
    the file and mapped each time it is asked for)."""

    def __init__(self, name, dims, shape, attrs, values, dtype=np.float64):
        self._attrs = dict(attrs)
        self.name, self.dimensions = name, tuple(dims)
        self.shape, self.dtype = tuple(int(n) for n in shape), dtype
        self._values = values

    @property
    def ndim(self):
        return len(self.shape)

    @property
    def size(self):
        return int(np.prod(self.shape))

    def __getitem__(self, key):
        a = np.asarray(self._values())
        if a.ndim == 0 and isinstance(key, slice):      # scalar[:]
            return a
        return a[key]

    def __getattr__(self, name):
        if name.startswith("_") or name not in self._attrs:
            raise AttributeError(name)
        return self._attrs[name]

    def getncattr(self, name):
        try:
            return self._attrs[name]
        except KeyError:
            raise AttributeError(name) from None

    def ncattrs(self):
        return list(self._attrs)

    def set_auto_mask(self, flag):
        pass

    def set_auto_maskandscale(self, flag):
        pass


def same(var, name=None, attrs=None):
    """A Var with the values of a variable of the file as they are."""
    a = {k: var.getncattr(k) for k in var.ncattrs()} if attrs is None \
        else attrs
    return Var(name or var.name, var.dimensions, var.shape, a,
               lambda: var[:], var.dtype)


class View:
    """dims: [Dim]; variables: [Var] in the order of the file; source:
    the Dataset they come from (closed with the View)."""

    def __init__(self, source, dims, variables):
        self.source = source
        self.dimensions = {d.name: d for d in dims}
        self.variables = {v.name: v for v in variables}

    def __getitem__(self, name):
        return self.variables[name]

    def __contains__(self, name):
        return name in self.variables

    def set_auto_mask(self, flag):
        pass

    def set_auto_maskandscale(self, flag):
        pass

    def close(self):
        self.source.close()
