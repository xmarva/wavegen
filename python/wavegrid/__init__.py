"""Wavegrid: scattered measurements -> continuous field with honest uncertainty. Needs only numpy.

    import wavegrid as wg
    field = wg.fit(lon, lat, pressure, geographic=True)
    mean, sd = field.predict(lon_new, lat_new)          # value and its standard deviation
    gx, _    = field.predict(lon_new, lat_new, "fx")    # exact derivative, per km
    print(field.report, field.cross_validate("block"))

    wind = wg.fit(lon, lat, u=u, v=v, geographic=True)  # vector field, Helmholtz decomposition
    curl, curl_sd = wind.predict(lon_new, lat_new, "curl")

Same algorithm as app/engine.js, number for number (tests/test_python.py checks it).
Hilbert-space Gaussian process: Solin & Sarkka (2020), doi:10.1007/s11222-019-09886-w.
"""
import numpy as np

__all__ = ["fit", "Field", "Projection"]
__version__ = "0.1.0"

BETA, EARTH = 10.0, 6371.0088
NU = {"m32": 1.5, "m52": 2.5, "se": np.inf}
A0 = {"m52": 5 / 3, "se": 1.0}


# ---------------------------------------------------------------- covariances
def _k(kind, r):
    if kind == "se":
        return np.exp(-r * r / 2)
    s = np.sqrt(2 * NU[kind]) * r
    return (1 + s + (s * s / 3 if kind == "m52" else 0)) * np.exp(-s)


def _ab(kind, r):
    """-d2k/dxi dxj = a*delta_ij - b*xi*xj, r in units of the correlation length."""
    if kind == "se":
        e = np.exp(-r * r / 2)
        return e, e
    s = np.sqrt(5) * r
    return 5 / 3 * (1 + s) * np.exp(-s), 25 / 3 * np.exp(-s)


def _spectrum(kind, q, lx, ly):
    nu = NU[kind]
    if nu == np.inf:
        return 2 * np.pi * lx * ly * np.exp(-q / 2)
    return 4 * np.pi * nu * (2 * nu) ** nu * lx * ly * (2 * nu + q) ** -(nu + 1)


def _tail(kind, vector, w):
    q, nu = w * w, NU[kind]
    if nu == np.inf:
        return (1 + q / 2 if vector else 1) * np.exp(-q / 2)
    if not vector:
        return (2 * nu / (2 * nu + q)) ** nu
    g = lambda u: u ** (1 - nu) / (nu - 1) - 2 * nu * u**-nu / nu
    return g(2 * nu + q) / g(2 * nu)


def _cutoff(kind, vector, share):
    lo, hi = 0.0, 60.0
    for _ in range(60):
        m = (lo + hi) / 2
        lo, hi = (m, hi) if _tail(kind, vector, m) > share else (lo, m)
    return hi


# ---------------------------------------------------------------- deterministic subsets, as in the web app
def _rng(seed):
    a, m = seed, 0xFFFFFFFF

    def step():
        nonlocal a
        a = (a + 0x6D2B79F5) & m
        t = ((a ^ (a >> 15)) * (1 | a)) & m
        t = ((t + (((t ^ (t >> 7)) * (61 | t)) & m)) & m) ^ t
        return ((t ^ (t >> 14)) & m) / 4294967296
    return step


def _shuffled(n, rand):
    a = list(range(n))
    for i in range(n - 1, 0, -1):
        j = int(rand() * (i + 1))
        a[i], a[j] = a[j], a[i]
    return a


# ---------------------------------------------------------------- hyperparameters
def _nelder_mead(f, x0, step, max_eval, tol):
    n, evals = len(x0), 0

    def ev(x):
        nonlocal evals
        evals += 1
        return f(x)
    s = [(ev(x0), list(x0))]
    for i in range(n):
        x = list(x0)
        x[i] += step
        s.append((ev(x), x))
    key = lambda p: p[0]
    s.sort(key=key)
    while evals < max_eval and s[n][0] - s[0][0] > tol:
        c = [sum(p[1][i] for p in s[:n]) / n for i in range(n)]
        at = lambda t: [v + t * (s[n][1][i] - v) for i, v in enumerate(c)]
        x = at(-1)
        y = ev(x)
        if y < s[0][0]:
            x2 = at(-2)
            y2 = ev(x2)
            s[n] = (y2, x2) if y2 < y else (y, x)
        elif y < s[n - 1][0]:
            s[n] = (y, x)
        else:
            x2 = at(-0.5 if y < s[n][0] else 0.5)
            y2 = ev(x2)
            if y2 < min(y, s[n][0]):
                s[n] = (y2, x2)
            else:
                for i in range(1, n + 1):
                    z = [s[0][1][d] + 0.5 * (v - s[0][1][d]) for d, v in enumerate(s[i][1])]
                    s[i] = (ev(z), z)
        s.sort(key=key)
    return s[0]


def _unpack(t, mode):
    e = np.exp
    if mode == "scalar":
        return dict(lx=e(t[0]), ly=e(t[1]), rho=e(t[2]))
    if mode == "iso":
        return dict(lx=e(t[0]), ly=e(t[0]), rho=e(t[1]))
    if mode == "divfree":
        return dict(lpsi=e(t[0]), lphi=1.0, share=0.0, rho=e(t[1]))
    return dict(lpsi=e(t[0]), lphi=e(t[1]), share=1 / (1 + e(-t[2])), rho=e(t[3]))


class _Data:
    pass


def _exact_cov(D, pts, kind, h):
    x, y = D.x[pts], D.y[pts]
    dx, dy = x[:, None] - x[None], y[:, None] - y[None]
    if not D.vector:
        A = _k(kind, np.hypot(dx / h["lx"], dy / h["ly"])) + BETA
        if D.trend:
            A += BETA * (np.outer(x, x) + np.outer(y, y))
        A[np.diag_indices_from(A)] += h["rho"] * D.rel[pts] ** 2 + 1e-9
        return A
    r, n = np.hypot(dx, dy), len(pts)
    A = np.empty((2 * n, 2 * n))
    a1, b1 = _ab(kind, r / h["lpsi"])
    a2, b2 = _ab(kind, r / h["lphi"])
    s1, s2 = (1 - h["share"]) / A0[kind], h["share"] / A0[kind]
    a1, b1, a2, b2 = s1 * a1, s1 * b1 / h["lpsi"] ** 2, s2 * a2, s2 * b2 / h["lphi"] ** 2
    A[::2, ::2] = a1 - b1 * dy * dy + a2 - b2 * dx * dx + BETA
    A[1::2, 1::2] = a1 - b1 * dx * dx + a2 - b2 * dy * dy + BETA
    A[::2, 1::2] = A[1::2, ::2] = (b1 - b2) * dx * dy
    obs = np.stack([2 * np.asarray(pts), 2 * np.asarray(pts) + 1], 1).ravel()
    A[np.diag_indices_from(A)] += h["rho"] * D.rel[obs] ** 2 + 1e-9
    return A


def _likelihood(D, blocks, kind, h):
    Q = ld = n = 0.0
    for pts in blocks:
        try:
            L = np.linalg.cholesky(_exact_cov(D, pts, kind, h))
        except np.linalg.LinAlgError:
            return 1e12, 1.0
        t = D.t[np.stack([2 * np.asarray(pts), 2 * np.asarray(pts) + 1], 1).ravel()] if D.vector else D.t[pts]
        b = np.linalg.solve(L, t)
        Q += b @ b
        ld += 2 * np.log(np.diag(L)).sum()
        n += len(t)
    sf2 = max(Q / n, 1e-12)
    return 0.5 * (n * np.log(sf2) + ld + n * (1 + np.log(2 * np.pi))), sf2


def _objective(D, blocks, kind, mode):
    def f(t):
        h, pen = _unpack(t, mode), 0.0
        for v in t[:2] if mode in ("helmholtz", "scalar") else t[:1]:
            pen += 0.5 * ((v - np.log(0.4)) / 1.5) ** 2 + 50 * max(0, v - np.log(3)) ** 2 + 50 * max(0, np.log(D.lmin) - v) ** 2
        r = np.log(h["rho"])
        pen += 50 * max(0, r - np.log(50)) ** 2 + 50 * max(0, np.log(1e-5) - r) ** 2
        if mode == "helmholtz":
            pen += 0.5 * (t[2] / 2) ** 2
        return _likelihood(D, blocks, kind, h)[0] + pen
    return f


def _optimise(D, kernel, mode):
    n, per = len(D.x), 2 if D.vector else 1
    kinds = [kernel] if kernel != "auto" else ["m52", "se"] if D.vector else ["m32", "m52", "se"]
    small = [np.array(_shuffled(n, _rng(3))[: 160 // per])]
    if n * per <= 500:
        full = [np.arange(n)]
    else:  # pooled likelihood of two domain-wide and four local blocks
        k, s = 240 // per, _shuffled(n, _rng(7))
        full = [np.array(s[:k]), np.array(s[k: 2 * k])]
        for c in range(4):
            p = s[int(n * (c + 0.5) / 4)]
            full.append(np.lexsort((np.arange(n), (D.x - D.x[p]) ** 2 + (D.y - D.y[p]) ** 2))[:k])

    def start(l):
        a, r = np.log(l), np.log(0.1)
        return [a, a, r] if mode == "scalar" else [a, r] if mode in ("iso", "divfree") else [a, a, 0.0, r]
    best = None
    for kind in kinds:
        f, b = _objective(D, small, kind, mode), None
        for l in (0.12, 0.35, 0.9):
            s = _nelder_mead(f, start(l), 0.6, 70, 0.02)
            b = s if b is None or s[0] < b[0] else b
        F = _objective(D, full, kind, mode)(b[1])
        if best is None or F < best[0]:
            best = (F, kind, b[1])
    _, x = _nelder_mead(_objective(D, full, best[1], mode), best[2], 0.25, 70, 0.01)
    h = _unpack(x, mode)
    h.update(kernel=best[1], mode=mode)
    h["nll"], h["sf2"] = _likelihood(D, full, best[1], h)
    return h


# ---------------------------------------------------------------- the wave basis
OPS = {  # terms (coefficient, order in x, order in y) per potential; which axis scale divides the result
    "f": ([[(1, 0, 0)]], 0), "fx": ([[(1, 1, 0)]], 1), "fy": ([[(1, 0, 1)]], 2),
    "u": ([[(-1, 0, 1)], [(1, 1, 0)]], 0), "v": ([[(1, 1, 0)], [(1, 0, 1)]], 0),
    "div": ([[], [(1, 2, 0), (1, 0, 2)]], 1), "curl": ([[(1, 2, 0), (1, 0, 2)], []], 1),
    "exx": ([[(-1, 1, 1)], [(1, 2, 0)]], 1), "eyy": ([[(1, 1, 1)], [(1, 0, 2)]], 1),
    "exy": ([[(0.5, 2, 0), (-0.5, 0, 2)], [(1, 1, 1)]], 1),
}


class _Block:
    def __init__(self, kind, vector, lx, ly, variance, S, cap, rho):
        self.Lx, self.Ly = S[0] + max(0.1 * S[0], 1.75 * lx), S[1] + max(0.1 * S[1], 1.75 * ly)
        want = _cutoff(kind, vector, min(0.01, max(1e-5, 0.1 * rho)))
        W = min(want, np.sqrt(cap * np.pi * lx * ly / (self.Lx * self.Ly)))
        j = np.arange(1, int(W * 2 * self.Lx / (np.pi * lx)) + 2)
        k = np.arange(1, int(W * 2 * self.Ly / (np.pi * ly)) + 2)
        J, K = np.meshgrid(j, k, indexing="ij")
        q = (J * np.pi / (2 * self.Lx) * lx) ** 2 + (K * np.pi / (2 * self.Ly) * ly) ** 2
        keep = q <= W * W
        self.wx, self.wy = J[keep] * np.pi / (2 * self.Lx), K[keep] * np.pi / (2 * self.Ly)
        self.amp = np.sqrt(variance * _spectrum(kind, q[keep], lx, ly) / (self.Lx * self.Ly))
        self.kept, self.capped = 1 - _tail(kind, vector, W), bool(W < want)

    def features(self, terms, x, y):
        out = np.zeros((len(x), len(self.amp)))
        if not terms:
            return out
        ax, ay = np.outer(x + self.Lx, self.wx), np.outer(y + self.Ly, self.wy)
        d = lambda a, w, o: np.sin(a) if o == 0 else w * np.cos(a) if o == 1 else -w * w * np.sin(a)
        for c, ox, oy in terms:
            out += c * d(ax, self.wx, ox) * d(ay, self.wy, oy)
        return out * self.amp


class Projection:
    """Oblique stereographic (conformal) map plane around the centre of the data, in km."""

    def __init__(self, lon0, lat0):
        self.lon0, self.lat0 = lon0, lat0

    def __call__(self, lon, lat):
        l, p, p0 = np.radians(np.asarray(lon) - self.lon0), np.radians(lat), np.radians(self.lat0)
        k = 2 * EARTH / (1 + np.sin(p0) * np.sin(p) + np.cos(p0) * np.cos(p) * np.cos(l))
        return k * np.cos(p) * np.sin(l), k * (np.cos(p0) * np.sin(p) - np.sin(p0) * np.cos(p) * np.cos(l))

    def north(self, lon, lat):
        """Unit vector of true north in the plane."""
        a, b = self(lon, np.asarray(lat) - 0.01), self(lon, np.asarray(lat) + 0.01)
        d = np.array([b[0] - a[0], b[1] - a[1]])
        return d / np.hypot(*d)


# ---------------------------------------------------------------- the fitted field
class Field:
    """Result of :func:`fit`."""

    def _rows(self, op, X, Y):
        terms = OPS[op][0]
        cols = [b.features(terms[i], X, Y) for i, b in enumerate(self.blocks)]
        o, z = np.ones_like(X), np.zeros_like(X)
        t = {"f": [o, X, Y], "fx": [z, o, z], "fy": [z, z, o], "u": [o, z], "v": [z, o]}.get(op, [z, z])[: self.q]
        return np.hstack(cols + [np.stack(t, 1) * self.t_amp])

    def _whitened(self, idx=slice(None)):
        X, Y, per = self.D.x[idx], self.D.y[idx], self.per
        if not self.vector:
            return self._rows("f", X, Y) / self.noise_at[idx, None]
        Z = np.empty((2 * len(X), self.p))
        Z[::2], Z[1::2] = self._rows("u", X, Y), self._rows("v", X, Y)
        return Z / self.noise_at.reshape(-1, per)[idx].reshape(-1, 1)

    def _solve(self, Z, y):
        self.dual = Z.shape[0] <= self.p
        A = Z @ Z.T if self.dual else Z.T @ Z
        A[np.diag_indices_from(A)] += 1
        self.L = np.linalg.cholesky(A)
        s = lambda b: np.linalg.solve(self.L.T, np.linalg.solve(self.L, b))
        self.Z = Z
        self.w = Z.T @ s(y) if self.dual else s(Z.T @ y)

    def _var(self, R):
        if not self.dual:
            return (np.linalg.solve(self.L, R.T) ** 2).sum(0)
        return np.maximum(0, (R * R).sum(1) - (np.linalg.solve(self.L, self.Z @ R.T) ** 2).sum(0))

    def predict(self, x, y, what=None, sd=True):
        """Mean and standard deviation at new points.

        what: "f", "fx", "fy" for a scalar field; "u", "v", "div", "curl", "exx", "eyy", "exy" for a vector field.
        Derivatives are per unit of x (per km when geographic). With geographic vectors "u" and "v" are
        the components along the map plane; use :meth:`east_north` for true east and north.
        """
        what = what or ("u" if self.vector else "f")
        x, y = np.atleast_1d(np.asarray(x, float)), np.atleast_1d(np.asarray(y, float))
        shape = np.broadcast(x, y).shape
        x, y = (np.broadcast_to(v, shape).ravel() for v in (x, y))
        if self.projection:
            x, y = self.projection(x, y)
        k = self.sd / (1, self.sx, self.sy)[OPS[what][1]]
        m, s = np.empty(len(x)), np.empty(len(x))
        for i in range(0, len(x), 2048):
            R = self._rows(what, (x[i:i + 2048] - self.cx) / self.sx, (y[i:i + 2048] - self.cy) / self.sy)
            m[i:i + 2048] = R @ self.w * k
            if sd:
                s[i:i + 2048] = np.sqrt(self._var(R)) * k
        m += {"f": self.mean[0], "u": self.mean[0], "v": self.mean[-1]}.get(what, 0)
        return (m.reshape(shape), s.reshape(shape)) if sd else m.reshape(shape)

    def east_north(self, lon, lat):
        """True east and north components of a geographic vector field."""
        u, v = self.predict(lon, lat, "u", sd=False), self.predict(lon, lat, "v", sd=False)
        nx, ny = self.projection.north(np.asarray(lon, float), np.asarray(lat, float))
        return u * ny - v * nx, u * nx + v * ny

    def cross_validate(self, scheme="block", groups=None):
        """Hold out whole folds and refit. scheme: "random", "block" (spatial tiles) or "group" (needs groups)."""
        fold = self._folds(scheme, groups)
        y, Z, full = self.y, self._whitened(), (self.L, self.w, self.Z, self.dual)
        res, sd = np.empty(len(y)), np.empty(len(y))
        per_obs = np.repeat(fold, self.per)
        try:
            for f in np.unique(fold):
                out = per_obs == f
                self._solve(Z[~out], y[~out])
                res[out] = y[out] - Z[out] @ self.w
                sd[out] = np.sqrt(1 + self._var(Z[out]))
        finally:
            self.L, self.w, self.Z, self.dual = full
        z, scale = np.abs(res) / sd, self.noise_at * self.sd
        return dict(scheme=scheme, folds=len(np.unique(fold)), rmse=float(np.sqrt(np.mean((res * scale) ** 2))),
                    cover90=float(np.mean(z < 1.6449)), cover50=float(np.mean(z < 0.6745)), residual=res * scale, sd=sd * scale)

    def _folds(self, scheme, groups):
        n, rand = self.n, _rng(11)
        if scheme == "group":
            g = list(dict.fromkeys(groups))
            o, k = _shuffled(len(g), rand), min(10, len(g))
            at = {v: o[i] % k for i, v in enumerate(g)}
            return np.array([at[v] for v in groups])
        if scheme == "block":
            x, y = self.D.x, self.D.y
            c = np.minimum(5, 6 * (x - x.min()) // np.ptp(x)) * 6 + np.minimum(5, 6 * (y - y.min()) // np.ptp(y))
            used = np.unique(c)
            o = _shuffled(len(used), rand)
            return np.array([o[i] % 5 for i in np.searchsorted(used, c)])
        fold = np.empty(n, int)
        fold[_shuffled(n, rand)] = np.arange(n) % 5
        return fold

    @property
    def report(self):
        h, b = self.hyper, [b for b in self.blocks if len(b.amp)]
        r = dict(kernel=h["kernel"], waves=self.p - self.q, signal=self.sd * np.sqrt(h["sf2"]), noise=self.noise * self.sd,
                 unresolved=self.sd * np.sqrt(self.missing * h["sf2"]), capped=any(v.capped for v in b))
        r.update(dict(lpsi=h["lpsi"] * self.sx, lphi=h["lphi"] * self.sx, divShare=h["share"]) if self.vector
                 else dict(lx=h["lx"] * self.sx, ly=h["ly"] * self.sy))
        return {k: (float(v) if isinstance(v, (float, np.floating)) else v) for k, v in r.items()}


def fit(x, y, z=None, *, u=None, v=None, err=None, err_v=None, geographic=False, kernel="auto",
        trend=False, isotropic=False, vector_mode="helmholtz", max_waves=None, hyper=None):
    """Fit a scalar field z(x, y), or a vector field (u, v)(x, y).

    geographic  x, y are longitude and latitude in degrees (u, v then point east and north)
    err, err_v  quoted standard errors; they set relative weights and their common factor is estimated
    kernel      "auto", "m32", "m52" or "se" (smoothness: rough, medium, very smooth)
    trend       add a linear trend (scalar fields)
    vector_mode "helmholtz" (default) or "divfree" for incompressible flow
    """
    M = Field()
    x, y = np.asarray(x, float), np.asarray(y, float)
    M.vector, M.n = u is not None, len(x)
    M.per = per = 2 if M.vector else 1
    comps = [np.asarray(c, float) for c in ((u, v) if M.vector else (z,))]
    if any(not np.isfinite(a).all() for a in [x, y] + comps):
        raise ValueError("x, y and values must be finite; drop missing rows first")
    if M.n < 8:
        raise ValueError("at least 8 points are needed")
    M.projection = None
    if geographic:
        lo, la = np.radians(x), np.radians(y)
        c = [(np.cos(la) * np.cos(lo)).sum(), (np.cos(la) * np.sin(lo)).sum(), np.sin(la).sum()]
        half_up = lambda a: np.floor(a * 100 + 0.5) / 100
        M.projection = P = Projection(half_up(np.degrees(np.arctan2(c[1], c[0]))), half_up(np.degrees(np.arctan2(c[2], np.hypot(c[0], c[1])))))
        if M.vector:
            nx, ny = P.north(x, y)
            comps = [comps[0] * ny + comps[1] * nx, -comps[0] * nx + comps[1] * ny]
        x, y = P(x, y)
    rx, ry = np.ptp(x) / 2, np.ptp(y) / 2
    if not (rx > 0 and ry > 0):
        raise ValueError("points must spread along both axes")
    mixed, big = not M.vector and max(rx, ry) / min(rx, ry) > 20, max(rx, ry)
    M.cx, M.cy = (x.min() + x.max()) / 2, (y.min() + y.max()) / 2
    M.sx, M.sy = (rx, ry) if mixed else (big, big)
    M.mean = [c.mean() for c in comps]
    M.sd = np.sqrt(sum(((c - m) ** 2).sum() for c, m in zip(comps, M.mean)) / (M.n * per))
    if not M.sd > 0:
        raise ValueError("all values are the same")
    M.D = D = _Data()
    D.vector, D.trend = M.vector, bool(trend and not M.vector)
    D.x, D.y = (x - M.cx) / M.sx, (y - M.cy) / M.sy
    D.t = np.stack([(c - m) / M.sd for c, m in zip(comps, M.mean)], 1).ravel()
    D.rel = np.ones(M.n * per)
    if err is not None:
        e = np.stack([np.broadcast_to(np.asarray(a, float), M.n) for a in ((err, err if err_v is None else err_v) if M.vector else (err,))], 1).ravel()
        good = e > 0
        ref = np.sqrt(np.mean(e[good] ** 2)) if good.any() else 1.0
        D.rel = np.where(good, np.maximum(0.05, np.where(good, e, 1) / ref), 1.0)
    nn = []
    for i in range(0, M.n, int(np.ceil(M.n / 300))):
        d = (D.x - D.x[i]) ** 2 + (D.y - D.y[i]) ** 2
        d = d[d > 1e-12]
        nn.append(np.sqrt(d.min()) if len(d) else np.inf)
    D.lmin = min(0.3, max(0.005, sorted(nn)[len(nn) // 2] * 0.5))

    mode = vector_mode if M.vector else "iso" if isotropic else "scalar"
    M.hyper = h = dict(hyper, mode=mode) if hyper else _optimise(D, kernel, mode)
    kind, S, N = h["kernel"], (rx / M.sx, ry / M.sy), M.n * per
    cap = max_waves or (2000 if N <= 1000 else 1000 if M.vector else 1500)
    if M.vector:  # potentials are in units of velocity * length
        M.blocks = [_Block(kind, True, h["lpsi"], h["lpsi"], h["sf2"] * (1 - h["share"]) / A0[kind] * h["lpsi"] ** 2, S, cap / 2, h["rho"])]
        if mode != "divfree":
            M.blocks.append(_Block(kind, True, h["lphi"], h["lphi"], h["sf2"] * h["share"] / A0[kind] * h["lphi"] ** 2, S, cap / 2, h["rho"]))
        parts = [1 - h["share"], h["share"]]
    else:
        M.blocks, parts = [_Block(kind, False, h["lx"], h["ly"], h["sf2"], S, cap, h["rho"])], [1]
    M.q = 2 if M.vector else 3 if D.trend else 1
    M.p = sum(len(b.amp) for b in M.blocks) + M.q
    M.t_amp, M.noise = np.sqrt(BETA * h["sf2"]), np.sqrt(h["rho"] * h["sf2"])
    M.missing = sum(s * (1 - b.kept) for s, b in zip(parts, M.blocks))
    M.noise_at = np.sqrt(M.noise**2 * D.rel**2 + M.missing * h["sf2"])
    M.y = D.t / M.noise_at
    M._solve(M._whitened(), M.y)
    return M
