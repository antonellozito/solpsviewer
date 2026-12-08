"""The request language of b2plot, interpreted on the local data: words,
integers, reals and quoted strings, read left to right; numbers and
strings go to their stacks, every other word (lower case, its first 8
characters) is a data label that pushes a field, an operation on the
stacks or a command that sends an answer (guifield, guivect, guiclv,
guiface). A request is answered here only when every word of it is known
(supported); the answers are the decoded messages b2pl.exe sends."""

import heapq
import math

import numpy as np

from .. import kernels
from ..mesh import messages
from ..mesh.metric import intvertex
from .texts import e15_8, plot_label

WORD = 8                               # b2plot keeps 8 characters of a word


# ------------------------------------------------------------- tokens
def tokens(text):
    """[(kind, value)] of a request: kind 'i' integer, 'r' real, 's'
    string, 'w' word (lower case, 8 characters)."""
    out = []
    for line in text.splitlines():
        s = line.rstrip()
        if s.lstrip().startswith("#"):
            continue
        i, n = 0, len(s)
        while i < n:
            c = s[i]
            if c == " " or c == "\t":
                i += 1
                continue
            if c == "!":
                break
            if c in "'\"":
                j, buf = i + 1, []
                while True:
                    k = s.find(c, j)
                    if k < 0:
                        buf.append(s[j:])
                        i = n
                        break
                    buf.append(s[j:k])
                    if s[k + 1:k + 2] == c:          # doubled quote
                        buf.append(c)
                        j = k + 2
                        continue
                    i = k + 1
                    break
                out.append(("s", "".join(buf)))
                continue
            j = i
            while j < n and s[j] not in " \t":
                j += 1
            word = s[i:j]
            i = j
            num = _number(word)
            if num is not None:
                out.append(num)
            else:
                out.append(("w", word[:WORD].lower()))
    return out


def _digits(s, k):
    """b2plot's getint: the integer of the digits from k on, their count,
    the position after them."""
    j = k
    while j < len(s) and s[j].isdigit():
        j += 1
    return (int(s[k:j]) if j > k else 0), j - k, j


def _number(word):
    """A number token as b2plot's symbol reads it, or None for a word:
    an integer, or a real as integer + (fraction digits read as an
    integer, made single precision)/10**digits, times 10**exponent."""
    if not word or not (word[0].isdigit() or word[0] in "+-."):
        return None
    k, neg = 0, False
    if word[0] in "+-":
        neg = word[0] == "-"
        k = 1
        if k >= len(word) or not (word[k].isdigit() or word[k] == "."):
            return None
    ival, nd, k = _digits(word, k)
    if k == len(word):
        return ("i", -ival if neg else ival)
    if word[k] not in ".eE":
        return None
    rval = float(ival)
    if word[k] == ".":
        frac, nd, k = _digits(word, k + 1)
        rval = rval + float(np.float32(frac)) / 10.0 ** nd
        if neg:
            rval = -rval
        if k == len(word):
            return ("r", rval)
        if word[k] not in "eE":
            return None
    if word[k] in "eE":
        if neg and rval > 0.0:
            rval = -rval
        k += 1
        eneg = False
        if k < len(word) and word[k] in "+-":
            eneg = word[k] == "-"
            k += 1
        e, nd, k = _digits(word, k)
        if k != len(word):
            return None
        rval = rval * 10.0 ** float(np.float32(-e if eneg else e))
    return ("r", rval)


# ------------------------------------------------------------- fields
class Field:
    """A matrix stack entry: values (nCv, nz), component names, label."""

    def __init__(self, values, texts, label=""):
        self.values = np.asarray(values, float)
        if self.values.ndim == 1:
            self.values = self.values[:, None]
        self.texts = list(texts)[:self.values.shape[1]]
        while len(self.texts) < self.values.shape[1]:
            self.texts.append(" ")
        self.label = label

    @property
    def nz(self):
        return self.values.shape[1]

    def copy(self):
        return Field(self.values.copy(), list(self.texts), self.label)


class StackError(RuntimeError):
    """A word b2plot refuses (too few stack entries, a bad argument);
    b2plot prints a line and goes on."""


class Machine:
    """One request on the run's data (run: engine.run.Run)."""

    def __init__(self, run):
        self.run = run
        self.ints, self.reals, self.strings, self.work = [], [], [], []
        self.levels = []                  # custom contour levels (clvs)
        self.ework, self.elevels = [], []  # the EIRENE stack, eclvs levels
        self.wwork = []                   # the wall stack
        self.out, self.console = [], []

    # ---------------------------------------------------------- driver
    def execute(self, text):
        for kind, value in tokens(text):
            if kind == "i":
                self.ints.append(value)
            elif kind == "r":
                self.reals.append(value)
            elif kind == "s":
                self.strings.append(value)
            else:
                self.word(value)
        return self.out, self.console

    def word(self, w):
        r = self.run
        lab = r.labels.get(w)
        if lab is not None:
            self.word_now = w
            try:
                got = lab(r, self)
            except StackError as err:
                self.console.append(" %s\n" % err)
                return
            if got is None:
                return
            values, texts, description = got
            self.push(values, texts)
            self.work[-1].label = plot_label(description, r.time,
                                             r.run_label)
            return
        op = OPS.get(w)
        if op is None:
            self.console.append(" solpsviewer: unknown word %s\n" % w)
            return
        try:
            op(self)
        except StackError as err:
            self.console.append(" %s\n" % err)

    def supported(self, text):
        """True when every word of text is known here (and every data
        label can be computed for this run)."""
        return not self.refused(text)

    def refused(self, text):
        """Why text is not answered here: the reason a data label gives
        for this run, "unknown" for a word not known here, "" if none."""
        labels = self.run.labels
        for kind, value in tokens(text):
            if kind != "w":
                continue
            lab = labels.get(value)
            if lab is not None:
                why = lab.available(self.run)
                if why:
                    return why
            elif value not in OPS:
                return "unknown"
            elif getattr(OPS[value], "needs", None):
                why = OPS[value].needs(self.run)
                if why:
                    return why if isinstance(why, str) else "unknown"
        return ""

    # ---------------------------------------------------------- stacks
    def push(self, values, texts):
        self.work.append(Field(values, texts))

    def need(self, ints=0, reals=0, strings=0, fields=0, efields=0,
             wfields=0):
        msgs = []
        if ints > len(self.ints):
            msgs.append("Insufficient data on integer stack")
        if reals > len(self.reals):
            msgs.append("Insufficient data on real stack")
        if strings > len(self.strings):
            msgs.append("Insufficient data on string stack")
        if fields > len(self.work):
            msgs.append("Insufficient data on matrix stack")
        if efields > len(self.ework):
            msgs.append("Insufficient data on Eirene stack")
        if wfields > len(self.wwork):
            msgs.append("Insufficient data on wall stack")
        if msgs:
            raise StackError("\n ".join(msgs))

    def pop_ints(self, n):
        for _ in range(n):
            self.ints.pop()


# ------------------------------------------------------------- operations
OPS = {}


def op(*names):
    def deco(f):
        for n in names:
            OPS[n[:WORD]] = f
        return f
    return deco


def _binary(m, f):
    """m+ m- m* m/ mmin mmax: elementwise on the top two fields, a single
    component broadcast; the result keeps the component names of the
    field with more components (of the top one when equal)."""
    m.need(fields=2)
    a, b = m.work[-2], m.work[-1]
    if a.nz != b.nz and a.nz != 1 and b.nz != 1:
        m.console.append(" Mismatch in ndim(2)'s in operands\n")
        return
    nz = max(a.nz, b.nz)
    va = a.values[:, [min(i, a.nz - 1) for i in range(nz)]]
    vb = b.values[:, [min(i, b.nz - 1) for i in range(nz)]]
    texts = [(a.texts[i] if a.nz > b.nz else b.texts[min(i, b.nz - 1)])
             if i < max(a.nz, b.nz) else " " for i in range(nz)]
    m.work[-2:] = [Field(f(va, vb), texts, "Special")]


@op("m+")
def _add(m):
    _binary(m, lambda a, b: a + b)


@op("m-")
def _sub(m):
    _binary(m, lambda a, b: a - b)


@op("m*")
def _mul(m):
    _binary(m, lambda a, b: a * b)


@op("m/")
def _div(m):
    def f(a, b):
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(b != 0.0, a / np.where(b != 0.0, b, 1.0), 0.0)
    _binary(m, f)


@op("mmin")
def _mmin(m):
    _binary(m, np.minimum)


@op("mmax")
def _mmax(m):
    _binary(m, np.maximum)


def _with_real(m, f):
    m.need(reals=1, fields=1)
    t = m.work[-1]
    t.values = f(t.values, m.reals[-1])
    m.reals.pop()
    t.label = "Special"


@op("rm+")
def _radd(m):
    _with_real(m, lambda v, r: v + r)


@op("rm-")
def _rsub(m):
    _with_real(m, lambda v, r: v - r)


@op("rm*")
def _rmul(m):
    _with_real(m, lambda v, r: v * r)


@op("rm/")
def _rdiv(m):
    m.need(reals=1, fields=1)
    if m.reals[-1] == 0.0:
        m.console.append(" Divide by zero, You lose\n")
        return
    _with_real(m, lambda v, r: v / r)


@op("rm**")
def _rpow(m):
    def f(v, r):
        if r == 0.0:
            return np.ones_like(v)
        with np.errstate(invalid="ignore", divide="ignore",
                         over="ignore"):
            return v ** r
    _with_real(m, f)


def _compare(f):
    def run(m):
        _with_real(m, lambda v, r: np.where(f(v, r), 1.0, 0.0))
    return run


OPS["mlt"] = _compare(np.less)
OPS["mle"] = _compare(np.less_equal)
OPS["meq"] = _compare(np.equal)
OPS["mne"] = _compare(np.not_equal)
OPS["mgt"] = _compare(np.greater)
OPS["mge"] = _compare(np.greater_equal)
OPS["rmmi"] = OPS["rmmin"] = lambda m: _with_real(m, np.minimum)
OPS["rmma"] = OPS["rmmax"] = lambda m: _with_real(m, np.maximum)


@op("abs")
def _abs(m):
    m.need(fields=1)
    t = m.work[-1]
    t.values = np.abs(t.values)
    t.label = t.label.rstrip() + " (ABS)"


@op("chs")
def _chs(m):
    m.need(fields=1)
    t = m.work[-1]
    t.values = -t.values
    lbl = t.label.rstrip()
    i = lbl.find(" (CHS)")
    t.label = lbl + " (CHS)" if i < 0 else lbl[:i] + lbl[i + 6:]


def _positive(f, strict):
    def run(m):
        m.need(fields=1)
        t = m.work[-1]
        v = t.values
        ok = v > 0.0 if strict else v >= 0.0
        with np.errstate(invalid="ignore", divide="ignore"):
            t.values = np.where(ok, f(np.where(ok, v, 1.0)), v)
        t.label = "Special"
    return run


OPS["log"] = _positive(np.log10, True)
OPS["ln"] = _positive(np.log, True)
OPS["sqrt"] = _positive(np.sqrt, False)


@op("exp")
def _exp(m):
    m.need(fields=1)
    t = m.work[-1]
    with np.errstate(over="ignore"):
        t.values = np.exp(t.values)
    t.label = "Special"


@op("drop")
def _drop(m):
    m.need(fields=1)
    m.work.pop()


@op("dup")
def _dup(m):
    m.need(fields=1)
    m.work.append(m.work[-1].copy())


@op("swap")
def _swap(m):
    m.need(fields=2)
    m.work[-2], m.work[-1] = m.work[-1], m.work[-2]


@op("over")
def _over(m):
    m.need(fields=2)
    m.work.append(m.work[-2].copy())


@op("zsel")
def _zsel(m):
    m.need(ints=1, fields=1)
    t, k = m.work[-1], m.ints[-1]
    if k < 0 or k >= t.nz:
        return                      # b2plot leaves the integer
    t.values = t.values[:, k:k + 1].copy()
    t.texts = [t.texts[k]]
    m.pop_ints(1)


@op("zrng")
def _zrng(m):
    m.need(ints=2, fields=1)
    t = m.work[-1]
    lo, hi = m.ints[-2], m.ints[-1]
    if lo > hi or not 0 <= lo <= t.nz - 1 or not 0 <= hi <= t.nz - 1:
        return
    t.values = t.values[:, lo:hi + 1].copy()
    t.texts = t.texts[lo:hi + 1]
    m.pop_ints(2)


@op("sumz")
def _sumz(m):
    m.need(ints=2, fields=1)
    t = m.work[-1]
    lo, hi = m.ints[-2], m.ints[-1]
    if lo == 0 and hi == 0:
        lo, hi = 0, t.nz - 1
    if hi == -1:
        hi = t.nz - 1
    if lo < 0 or hi > t.nz - 1 or lo > hi:
        m.console.append(" Parameters supplied to sumz were invalid\n")
        return
    s = t.values[:, lo].copy()
    for k in range(lo + 1, hi + 1):
        s = s + t.values[:, k]
    if lo != hi:
        t.label = t.label.rstrip() + " SUM" + t.texts[lo].rstrip() + \
            " to" + t.texts[hi].rstrip()
    else:
        t.label = t.label.rstrip() + t.texts[lo].rstrip()
    t.values = s[:, None]
    t.texts = [" "]
    m.pop_ints(2)


@op("rtom")
def _rtom(m):
    m.need(reals=1)
    r = m.reals.pop()
    f = Field(np.full(m.run.mesh.nCv, r), [" "], e15_8(r))
    m.work.append(f)


@op("glbl")
def _glbl(m):
    m.need(strings=1, fields=1)
    m.work[-1].label = plot_label(m.strings.pop())


# ---------------------------------------------------------- levels
@op("clvs")
def _clvs(m):
    m.need(ints=1)
    n = m.ints[-1]
    m.need(ints=1, reals=n)
    m.levels = [float(np.float32(r)) for r in m.reals[len(m.reals) - n:]] \
        if n else []
    del m.reals[len(m.reals) - n:]
    m.pop_ints(1)


@op("clvp")
def _clvp(m):
    m.need(ints=2, fields=1)
    ix = m.ints.pop()
    iy = m.ints.pop()
    t = m.work[-1]
    lv = None
    if t.nz != 1:
        m.console.append(" clvp: ns must be 1 - is %d\n" % t.nz)
    else:
        n = m.run.mesh.nCi
        lv = proportional_levels(t.values[:n, 0], m.run.mesh.cvVol[:n],
                                 ix, iy)
        if lv is None:
            m.console.append(" clvp: no nonzero data found\n")
    if lv is not None:
        m.levels = [float(np.float32(v)) for v in lv]
    t.label = "%s  {%4d%4d }" % (t.label.rstrip(), ix, iy)


def selection_order(a):
    """The order b2plot's sortda gives: for each place in turn the first
    smallest remaining value is swapped into it when it is smaller than
    the value there (nothing is smaller than NaN, NaN is never the
    smallest); the first smallest from a heap of (value, place)."""
    a = np.asarray(a, float)
    k = kernels.load("levels")
    if k is not None:
        return k.selection_order(a) - 1
    key = np.where(np.isnan(a), np.inf, a).tolist()
    ind = list(range(len(a)))
    heap = [(key[i], i, i) for i in range(len(a))]
    heapq.heapify(heap)
    for p in range(len(a) - 1):
        while True:
            _, pos, item = heap[0]
            if pos >= p and ind[pos] == item:
                break
            heapq.heappop(heap)
        if pos != p and not math.isnan(a[ind[p]]):
            moved = ind[p]
            ind[p], ind[pos] = item, moved
            heapq.heapreplace(heap, (key[moved], pos, moved))
    return np.array(ind)


def proportional_levels(values, vol, npplvp, npplvm):
    """Levels that split the integral of |value| vol in equal parts
    (npplvm negative ones first), as b2plot's clvp and eclvp, which keep
    them in the front of the sorted data; None when all values are 0."""
    k = kernels.load("levels")
    if k is not None:
        lv, n, status = k.proportional_levels(values, vol, npplvp, npplvm)
        return None if status else list(lv[:n])
    n = len(values)
    w = np.array(values, float)          # data, overwritten by the levels
    ind = selection_order(w)
    tot = neg = vtot = 0.0
    for i in range(n):
        tot = tot + abs(values[i] * vol[i])
        if values[i] < 0.0:
            neg = math.fma(-values[i], vol[i], neg)
        vtot = vtot + vol[i]
    if tot <= 0.0:
        return None
    npoplv = abs(npplvp)
    tt = v = 0.0
    lv = 0                               # levels found (in w[0:lv])
    mm, nn = 1, npoplv - 1
    if npplvm > 0 and neg > 0.0:
        nn = nn + npplvm - 1
        d = neg / npplvm
        f = d
        for mi in range(mm, n + 1):
            if lv < npplvm - 1:
                k = ind[mi - 1]
                tt = tt + abs(w[k] * vol[k])
                v = v + vol[k]
                if tt >= f:
                    lv += 1
                    if lv == npplvm - 1:
                        mm = mi + 1
                    w[lv - 1] = w[k]
                    f = f + d
    if npplvm >= 0:
        first = 0
        for mi in range(mm, n + 1):
            if first == 0:
                k = ind[mi - 1]
                if w[k] > 0.0:
                    first = mi
        mm = first
        if npplvp >= 0:
            nn += 1
            lv += 1
            w[lv - 1] = 0.0
        tot = tot - neg
    if npoplv > 0 and tot > 0.0:
        d = tot / npoplv
        f = d
        k = -1
        for mi in range(mm, n + 1):
            if mi < 1:
                continue
            if lv < nn:
                kk = k
                k = ind[mi - 1]
                tt = tt + abs(w[k] * vol[k])
                v = v + vol[k]
                if tt >= f:
                    ll = int(tt / d)
                    if ll - 1 > lv + 1:
                        # from the previous cell's value, 0 at the first
                        wh = w[kk] if kk >= 0 else 0.0
                        dh = (w[k] - wh) / (ll - lv)
                        for _ in range(lv + 1, ll):
                            lv += 1
                            wh = wh + dh
                            w[lv - 1] = wh
                    if lv < nn:
                        lv += 1
                        w[lv - 1] = w[k]
                        f = f + d
    return list(w[:lv])


@op("guiclv")
def _guiclv(m):
    lv = np.array(m.levels, float)
    m.out.append(messages.message(78, kind=1, n=len(lv), lev=lv))


# ---------------------------------------------------------- answers
def clip4(x):
    """Values as b2pl.exe sends them: limited to +-1e30, NaN kept."""
    x = np.asarray(x, float)
    return np.where(np.isnan(x), x, np.clip(x, -1.0e30, 1.0e30))


@op("guifield")
def _guifield(m):
    m.need(fields=1)
    t = m.work.pop()
    mesh = m.run.mesh
    vx = intvertex(mesh, t.values)
    m.out.append(messages.message(
        74, label=t.label.rstrip(), location=1, n=mesh.nCv, ncol=t.nz,
        columns=[s.rstrip() for s in t.texts],
        values=clip4(t.values.T.ravel()), nvx=mesh.nVx,
        vertex=clip4(vx.T.ravel())))


@op("guivect")
def _guivect(m):
    m.need(fields=2)
    p, r = m.work[-2], m.work[-1]
    del m.work[-2:]
    mesh = m.run.mesh
    nz = min(p.nz, r.nz)
    eb = mesh.cvEb
    s, t_ = eb[:, 0], eb[:, 1]
    sg = np.copysign(1.0, eb[:, 2])
    u, v = -eb[:, 1] * sg, eb[:, 0] * sg
    rst, ruv = np.sqrt(s ** 2 + t_ ** 2), np.sqrt(u ** 2 + v ** 2)
    vr = np.zeros((mesh.nCv, nz))
    vz = np.zeros((mesh.nCv, nz))
    ni = mesh.nCi
    for k in range(nz):
        ax, ay = p.values[:ni, k], r.values[:ni, k]
        vr[:ni, k] = ax * s[:ni] / rst[:ni] + ay * u[:ni] / ruv[:ni]
        vz[:ni, k] = ax * t_[:ni] / rst[:ni] + ay * v[:ni] / ruv[:ni]
    m.out.append(messages.message(
        75, label=p.label.rstrip(), label2=r.label.rstrip(), location=1,
        n=mesh.nCv, ncol=nz, columns=[x.rstrip() for x in p.texts[:nz]],
        vr=clip4(vr.T.ravel()), vz=clip4(vz.T.ravel()), nvx=mesh.nVx,
        vxr=clip4(intvertex(mesh, vr).T.ravel()),
        vxz=clip4(intvertex(mesh, vz).T.ravel())))


# the face arrays guiface sends: per species or one
_FACES_NS = ("fna", "fmo", "fna_32", "fna_52", "fhm", "fhp")
_FACES_1 = ("fne", "fhe", "fhi", "fht", "fch", "fhj", "fhn", "fni", "ft3d")


@op("guiface")
def _guiface(m):
    """The face array named on the string stack, both components on
    every face (fni: the particle flux of all species, ft3d: fht - fhj,
    as b2time sums them on the targets); a message for another name."""
    m.need(strings=1)
    name = m.strings.pop().strip()
    r = m.run
    if name in _FACES_NS:
        f = getattr(r, name)
    elif name == "fni":
        fna = r.fna
        f = np.zeros(fna.shape[:2])
        for s in range(fna.shape[2]):
            f = f + fna[:, :, s]
        f = f[:, :, None]
    elif name == "ft3d":
        f = (r.fht - r.fhj + 0.0)[:, :, None]
    elif name in _FACES_1:
        f = getattr(r, name)[:, :, None]
    else:
        m.out.append(messages.message(6, level=2, text="guiface: no face "
                                      "array " + name))
        return
    nz = f.shape[2]
    m.out.append(messages.message(
        82, name=name, nFc=r.mesh.nFc, ncol=nz,
        columns=[" "] if nz == 1 else [t.rstrip() for t in
                                       r.texts.species[:nz]],
        values=clip4(np.transpose(f, (2, 1, 0)).ravel())))


from . import amjuel, atomic, constants, eirene, functions  # noqa: E402,F401
from . import adf15, chords, movieframes, summers, wall  # noqa: E402,F401
from . import wallheatwords, wallrad  # noqa: E402,F401
