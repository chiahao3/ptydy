"""Fit the aberration function χ(k) of a reconstructed probe (no PtyRAD import needed).

Conventions are PtyRAD's (``ptyrad.optics.probe.make_stem_probe``, the same in 1.x and v2):

- the probe in the aperture plane is ``psi_k = A(k) exp(-1j chi(k))``, and
  ``psi = fftshift(ifft2(ifftshift(psi_k)))``; so ``psi_k = fftshift(fft2(ifftshift(psi)))``
  up to a constant;
- ``k = fftshift(fftfreq(N, dx))``, ``ky, kx = meshgrid(k, k, indexing="ij")`` (rows = y);
- χ in the Krivanek Cartesian form (Kirkland Eq. 2.22 expanded), ``alpha = lambda k``::

      chi = 2 pi / lambda * sum_nm (alpha^2)^((n + 1 - m) / 2) (C_nma X_m + C_nmb Y_m) / (n + 1)

  with ``X_m + i Y_m = (alpha_x + i alpha_y)^m``, i.e. ``C_nma = C_nm cos(m phi_nm)`` and
  ``C_nmb = C_nm sin(m phi_nm)``; coefficients in Å; ``C10 = -defocus`` (positive C10 is
  overfocus).

The fit (:func:`fit_aberrations`) takes one probe mode (the strongest by default) to k
space, keeps the pixels where its amplitude is above a fraction of the maximum (the
aperture), and

1. starts from a *linear* least-squares fit of the phase *differences* between neighbouring
   k pixels (``angle(psi[k + dk] conj(psi[k]))``): no phase unwrapping, valid as long as χ
   changes by less than π per pixel (otherwise the probe does not fit in its window);
2. refines all coefficients, a global phase and a tilt (``C01``, the probe's offset from
   the window centre) by nonlinear least squares on the complex residual
   ``sqrt(w) (exp(1j (theta + chi - phi0)) - 1)`` with ``w = |psi_k|^2``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np

HAIDER = {"C10": "C1", "C12": "A1", "C21": "B2", "C23": "A2", "C30": "C3", "C32": "S3",
          "C34": "A3", "C41": "B4", "C43": "D4", "C45": "A4", "C50": "C5", "C52": "S5",
          "C54": "R5", "C56": "A5"}
"""Krivanek order / symmetry -> Haider name (for display)."""
_NAME = re.compile(r"^C(\d)(\d)([ab]?)$")


def parse_name(name: str) -> tuple[int, int, str]:
    """``"C23b"`` -> ``(2, 3, "b")``; ``"C10"`` -> ``(1, 0, "")``."""
    m = _NAME.match(name)
    if not m:
        raise ValueError(f"not a Krivanek Cartesian aberration name: {name!r}")
    n, sym, part = int(m.group(1)), int(m.group(2)), m.group(3)
    if (sym == 0) != (part == "") or sym > n + 1 or (n + 1 - sym) % 2:
        raise ValueError(f"not a valid aberration term: {name!r}")
    return n, sym, part


def term_names(max_order: int = 3) -> list[str]:
    """Krivanek Cartesian names up to radial order ``max_order`` (``C10`` .. ``C34b`` for 3)."""
    names = []
    for n in range(1, max_order + 1):
        for m in range((n + 1) % 2, n + 2, 2):
            names += [f"C{n}{m}"] if m == 0 else [f"C{n}{m}a", f"C{n}{m}b"]
    return names


def _angular(ax: np.ndarray, ay: np.ndarray, m_max: int) -> tuple[list, list]:
    """``X_m``, ``Y_m`` = real / imaginary part of ``(ax + i ay)^m`` for ``m <= m_max``."""
    X, Y = [np.ones_like(ax)], [np.zeros_like(ax)]
    for m in range(m_max):
        X.append(X[m] * ax - Y[m] * ay)
        Y.append(X[m] * ay + Y[m] * ax)
    return X, Y


def basis(names: list[str], kx: np.ndarray, ky: np.ndarray, lambd: float) -> np.ndarray:
    """χ per unit coefficient: ``(len(names), *kx.shape)`` in rad / Å. ``"C01a"`` /
    ``"C01b"`` (a tilt: χ = 2π k·C01) are allowed too."""
    ax, ay = np.asarray(kx, float) * lambd, np.asarray(ky, float) * lambd
    a2 = ax * ax + ay * ay
    parsed = [(0, 1, n[-1]) if n in ("C01a", "C01b") else parse_name(n) for n in names]
    X, Y = _angular(ax, ay, max((p[1] for p in parsed), default=0))
    out = np.empty((len(names), *ax.shape))
    for i, (n, m, part) in enumerate(parsed):
        ang = Y[m] if part == "b" else X[m]
        out[i] = (2 * np.pi / lambd) * a2 ** ((n + 1 - m) / 2) * ang / (n + 1)
    return out


def chi_surface(coefficients: dict[str, float], kx: np.ndarray, ky: np.ndarray,
                lambd: float) -> np.ndarray:
    """χ(k) in rad for Krivanek Cartesian ``coefficients`` (Å)."""
    names = [n for n, v in coefficients.items() if v]
    if not names:
        return np.zeros(np.shape(kx))
    b = basis(names, kx, ky, lambd)
    return np.tensordot(np.array([coefficients[n] for n in names], float), b, axes=1)


def k_grid(shape: tuple[int, int], dx: float) -> tuple[np.ndarray, np.ndarray]:
    """``(kx, ky)`` in 1/Å on PtyRAD's centred grid (``fftshift(fftfreq(n, dx))``)."""
    ny, nx = shape
    ky1 = np.fft.fftshift(np.fft.fftfreq(ny, dx))
    kx1 = np.fft.fftshift(np.fft.fftfreq(nx, dx))
    ky, kx = np.meshgrid(ky1, kx1, indexing="ij")
    return kx, ky


def to_fourier(modes: np.ndarray) -> np.ndarray:
    """Real-space centred probe modes -> centred aperture-plane waves (PtyRAD's
    ``fftshift(fft2(ifftshift(.)))``, ``norm="ortho"``)."""
    return np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(modes, axes=(-2, -1)), norm="ortho"),
                           axes=(-2, -1))


@dataclass
class AberrationFit:
    coefficients: dict[str, float]
    """Krivanek Cartesian coefficients in Å (``C10``, ``C12a``, ...)."""
    probe_offset: tuple[float, float]
    """``[y, x]`` offset of the mode from the window centre in Å (the fitted tilt C01)."""
    mode: int
    mode_power: float
    """Fraction of the total probe intensity in the fitted mode."""
    phase_rms: float
    """Intensity-weighted RMS of the wrapped phase residual inside the aperture (rad)."""
    fidelity: float
    """``|<psi, model>|^2 / (|psi|^2 |model|^2)`` inside the aperture, ``model = |psi|
    exp(-1j chi)``: 1 when χ explains the whole phase."""
    alpha_mrad: float
    """Radius of the fitted aperture (from its area)."""
    chi: np.ndarray
    """Fitted χ (aberrations only, no tilt or global phase) on the k grid, rad."""
    residual: np.ndarray
    """Fitted minus saved phase (χ - :attr:`measured`), wrapped to (-π, π]; NaN outside the
    aperture."""
    measured: np.ndarray
    """``-angle(psi_k)`` with the tilt and global phase removed, wrapped; NaN outside."""
    support: np.ndarray
    amplitude: np.ndarray
    """``|psi_k|`` of the mode."""
    k_extent_mrad: tuple[float, float, float, float]
    """``(x_min, x_max, y_min, y_max)`` of the k grid (pixel edges) in mrad."""
    lambd: float
    max_order: int
    tilt: dict[str, float] = field(default_factory=dict)
    """The fitted tilt ``{"C01a": x, "C01b": y}`` in Å (χ = 2π k·C01): the probe's offset
    from the window centre. Removed from χ, the maps and the PtyRAD params."""
    global_phase: float = 0.0
    """The fitted global phase φ0 (rad), removed like the tilt."""
    tilt_phase: np.ndarray | None = None
    """``2π k·C01`` on the k grid, rad."""
    notes: list[str] = field(default_factory=list)

    @property
    def defocus(self) -> float:
        """``-C10`` (Å; positive = underfocus in PtyRAD's convention)."""
        return -self.coefficients.get("C10", 0.0)

    def polar(self) -> dict[str, tuple[float, float]]:
        """``{"C12": (magnitude Å, angle deg)}``; the angle is ``atan2(b, a) / m`` (the
        same as PtyRAD's ``phi_nm``)."""
        return _polar(self.coefficients)

    def haider(self) -> dict[str, float]:
        """Magnitudes by Haider name (``C1``, ``A1``, ``B2``, ...)."""
        return {HAIDER.get(k, k): v[0] for k, v in self.polar().items()}

    def as_ptyrad_yaml(self, decimals: int = 2) -> str:
        """The coefficients as PtyRAD params (v1: ``init_params.probe_aberrations``; v2:
        ``model.probe.init.aberrations``)."""
        body = ", ".join(f"{k}: {round(v, decimals):g}" for k, v in self.coefficients.items())
        return (f"probe_aberrations: {{{body}}}\n"
                "# v1: init_params.probe_aberrations;  v2: model.probe.init.aberrations\n"
                f"# fitted to probe mode {self.mode} ({100 * self.mode_power:.1f} % of the "
                f"intensity); phase RMS {self.phase_rms:.3f} rad, fidelity {self.fidelity:.4f}")

    def rows(self, tilt: bool = False) -> list[tuple[str, float, float, float]]:
        """``(name, value Å, magnitude Å, angle deg)`` per coefficient, for a table; with
        ``tilt``, ``C01a`` / ``C01b`` (the tilt) last."""
        coeffs = {**self.coefficients, **self.tilt} if tilt else self.coefficients
        polar = _polar(coeffs)
        out = []
        for name, v in coeffs.items():
            n, m, _ = parse_name(name)
            mag, ang = polar[f"C{n}{m}"]
            out.append((name, v, mag, ang))
        return out


    def saved_phase(self, tilt: bool = False) -> np.ndarray:
        """``-arg psi_k`` of the mode, wrapped, NaN outside the aperture: as saved with
        ``tilt``, else with the tilt and global phase removed (:attr:`measured`)."""
        if not tilt:
            return self.measured
        return np.where(self.support, _wrap(self.measured + self.tilt_phase
                                            - self.global_phase), np.nan)

    def fitted_phase(self, tilt: bool = False) -> np.ndarray:
        """χ (NaN outside the aperture); with ``tilt``, ``χ + 2π k·C01 - φ0``, the fitted
        model of the saved phase (wrapped)."""
        if not tilt:
            return np.where(self.support, self.chi, np.nan)
        return np.where(self.support, _wrap(self.chi + self.tilt_phase - self.global_phase),
                        np.nan)


def _wrap(phase: np.ndarray) -> np.ndarray:
    return np.angle(np.exp(1j * phase))


def _polar(coeffs: dict[str, float]) -> dict[str, tuple[float, float]]:
    out = {}
    for name in coeffs:
        n, m, part = parse_name(name)
        key = f"C{n}{m}"
        if key in out:
            continue
        if m == 0:
            out[key] = (coeffs[name], 0.0)
        else:
            a = coeffs.get(f"{key}a", 0.0)
            b = coeffs.get(f"{key}b", 0.0)
            out[key] = (float(np.hypot(a, b)), float(np.degrees(np.arctan2(b, a)) / m))
    return out


def mode_powers(modes: np.ndarray) -> np.ndarray:
    p = (np.abs(np.asarray(modes)) ** 2).sum((-2, -1)).astype(float)
    return p / p.sum() if p.sum() > 0 else p


def fit_aberrations(modes: np.ndarray, dx: float, lambd: float, max_order: int = 3,
                    mode: int | None = None, threshold: float = 0.25) -> AberrationFit:
    """Fit χ to probe mode ``mode`` (default: the strongest) of ``modes``
    (``(pmode, Ny, Nx)`` complex, real space, beam centred). ``threshold``: the aperture
    is where ``|psi_k|`` exceeds this fraction of its maximum."""
    from scipy.optimize import least_squares

    modes = np.asarray(modes)
    if modes.ndim == 2:
        modes = modes[None]
    powers = mode_powers(modes)
    mode = int(np.argmax(powers)) if mode is None else int(mode)
    pk = to_fourier(modes[mode].astype(np.complex128))
    amp = np.abs(pk)
    support = amp > threshold * amp.max()
    kx, ky = k_grid(pk.shape, dx)
    names = term_names(max_order)
    all_names = names + ["C01a", "C01b"]
    B = basis(all_names, kx, ky, lambd)  # (T, Ny, Nx)
    theta = np.angle(pk)
    notes: list[str] = []

    # 1. linear start from neighbour phase differences (theta = -chi + const)
    rows, rhs, wts = [], [], []
    for axis in (0, 1):
        sl0 = [slice(None)] * 2
        sl1 = [slice(None)] * 2
        sl0[axis], sl1[axis] = slice(None, -1), slice(1, None)
        sl0, sl1 = tuple(sl0), tuple(sl1)
        ok = support[sl0] & support[sl1]
        d_theta = np.angle(pk[sl1] * np.conj(pk[sl0]))[ok]
        dB = (B[(slice(None),) + sl1] - B[(slice(None),) + sl0])[:, ok]
        rows.append(dB.T)
        rhs.append(-d_theta)
        wts.append(np.sqrt(amp[sl0][ok] * amp[sl1][ok]))
    A = np.concatenate(rows)
    b = np.concatenate(rhs)
    w = np.concatenate(wts)
    if len(b) < len(all_names):
        raise ValueError("too few aperture pixels to fit the aberrations; lower the threshold "
                         "or the order")
    c0, *_ = np.linalg.lstsq(A * w[:, None], b * w, rcond=None)
    steep = np.abs(A @ c0)
    if steep.size and np.quantile(steep, 0.99) > 0.8 * np.pi:
        notes.append("χ changes by almost π per k pixel at the aperture edge: the probe may "
                     "not fit in its window and the fit may be unreliable")

    # 2. nonlinear refinement of all coefficients + global phase on the complex residual
    sw = amp[support]  # sqrt of the weight |psi_k|^2
    Bs = B[:, support]
    th = theta[support]
    phi0 = float(np.angle(np.sum(sw**2 * np.exp(1j * (th + np.tensordot(c0, Bs, 1))))))
    x0 = np.concatenate([c0, [phi0]])

    def resid(x):
        e = sw * np.exp(1j * (th + np.tensordot(x[:-1], Bs, 1) - x[-1]))
        r = e - sw
        return np.concatenate([r.real, r.imag])

    def jac(x):
        e = 1j * sw * np.exp(1j * (th + np.tensordot(x[:-1], Bs, 1) - x[-1]))
        J = np.concatenate([e[None] * Bs, -e[None]], 0).T  # (P, T + 1)
        return np.concatenate([J.real, J.imag], 0)

    sol = least_squares(resid, x0, jac=jac, method="lm", x_scale="jac", max_nfev=200)
    x = sol.x
    coeffs = {n: float(v) for n, v in zip(names, x[:len(names)], strict=True)}
    c01a, c01b, phi0 = float(x[len(names)]), float(x[len(names) + 1]), float(x[-1])

    chi = np.tensordot(x[:len(names)], B[:len(names)], 1)
    tilt = c01a * B[len(names)] + c01b * B[len(names) + 1]
    res_full = np.angle(pk * np.exp(1j * (chi + tilt - phi0)))
    residual = np.where(support, res_full, np.nan)
    measured = np.where(support, np.angle(np.exp(-1j * (theta + tilt - phi0))), np.nan)
    wt = amp[support] ** 2
    phase_rms = float(np.sqrt(np.sum(wt * res_full[support] ** 2) / np.sum(wt)))
    model = amp * np.exp(-1j * (chi + tilt))
    inner = np.sum((pk * np.conj(model))[support])
    fidelity = float(np.abs(inner) ** 2 / (np.sum(amp[support] ** 2) ** 2))
    dk_x = 1 / (pk.shape[1] * dx)
    dk_y = 1 / (pk.shape[0] * dx)
    alpha = float(np.sqrt(support.sum() * dk_x * dk_y / np.pi) * lambd * 1e3)
    ext = []
    for n, dk in ((pk.shape[1], dk_x), (pk.shape[0], dk_y)):
        lo = (-(n // 2) - 0.5) * dk
        ext += [1e3 * lambd * lo, 1e3 * lambd * (lo + n * dk)]
    return AberrationFit(
        coefficients=coeffs, probe_offset=(c01b, c01a), mode=mode,
        mode_power=float(powers[mode]), phase_rms=phase_rms, fidelity=fidelity,
        alpha_mrad=alpha, chi=chi, residual=residual, measured=measured, support=support,
        amplitude=amp, k_extent_mrad=tuple(ext), lambd=float(lambd), max_order=max_order,
        tilt={"C01a": c01a, "C01b": c01b}, global_phase=float(_wrap(phi0)), tilt_phase=tilt,
        notes=notes)
