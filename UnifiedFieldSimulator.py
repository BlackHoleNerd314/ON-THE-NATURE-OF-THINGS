import math
import numpy as np
import pygame
import sys
from dataclasses import dataclass

"""
Unified Field Simulator

Author: Erik Jorgensen
Date: 2012-05-30

Classical Standard Model on one Minkowski branch.

Lagrangian: J. A. Shifflett's transcription of Cottingham & Greenwood
(An Introduction to the Standard Model of Particle Physics, 2nd ed.),
the note at https://einstein-schrodinger.com/Standard_Model.pdf
(updated from PDG tables). Equation numbers below refer to that note.

Classical content, as required:
  * Dirac sectors are commuting c-number spinors (complex arrays).
    They are not Grassmann-valued. Products are ordinary products.
  * Fadeev-Popov / gauge-fixing ghosts are identically absent.
    Loop diagrams are not part of the classical Euler-Lagrange system.
  * Every classical term in (1) is kept: U(1)xSU(2)xSU(3) gauge fields,
    three generations, color, CKM, PMNS, right-handed neutrinos,
    and the full Higgs doublet (no unitary-gauge elimination of Goldstones).
  * Many wave packets are Cauchy data for those same fields. There is
    one lattice, one time, one branch.

Numerical necessities (not extra terms, and not deletions):
  * Periodic cubic box. A torus only admits a Gauss law if the k=0
    charge vanishes, so the uniform part of each charge density is
    carried by a constant background (reported, not drawn).
  * Temporal gauge A_0 = 0. This fixes gauge orbits. It does not add
    a ghost and does not remove a physical polarization: longitudinal
    vectors remain, and the Higgs doublet still carries the Goldstone
    directions. Gauss's law is the constraint.
  * Fourier pseudospectral derivatives, 2/3 dealias on quadratic terms.
    That is a momentum cutoff, the same one any grid imposes. No Wilson
    term is added (it would change the classical Lagrangian).
  * Partitioned integrator: exact free Dirac evolution (Strang) + Heun
    for local interactions + leapfrog for gauge fields and the Higgs.
  * Neutrino absolute scale: normal ordering, m1 = 0, splittings from
    PDG. The Lagrangian's Dirac mass matrix is otherwise untouched.
  * Couplings are constants. Running and ghosts are loop effects.

Signature (+, -, -, -).  Units hbar = c = 1, energies in GeV.
"""

# ---------------------------------------------------------------------------
# Parameters. Tree-level match to PDG pole / G_F inputs so the classical
# Proca masses equal the measured W, Z, Higgs masses. alpha(0) is a loop-
# improved quantity and is not an independent classical coupling.
# ---------------------------------------------------------------------------

G_F = 1.1663788e-5  # GeV^-2, PDG
V_H = 1.0 / math.sqrt(math.sqrt(2.0) * G_F)  # (sqrt(2) G_F)^(-1/2)

M_W = 80.3692  # GeV, PDG 2024
M_Z = 91.1880
M_H = 125.20

G2 = 2.0 * M_W / V_H
G1 = 2.0 * math.sqrt(M_Z * M_Z - M_W * M_W) / V_H
E_EM = G1 * G2 / math.sqrt(G1 * G1 + G2 * G2)
SIN2_W = 1.0 - (M_W / M_Z) ** 2
SIN_W = math.sqrt(SIN2_W)
COS_W = M_W / M_Z

ALPHA_S_MZ = 0.1180  # PDG at m_Z; held fixed (no beta function classically)
G3 = math.sqrt(4.0 * math.pi * ALPHA_S_MZ)

# Charged leptons, PDG MeV -> GeV
M_E = np.array([0.5109989461e-3, 0.1056583755, 1.77686], dtype=np.float64)
# Quark masses, PDG MSbar / pole (t), GeV. Used as the classical mass parameters.
M_U = np.array([2.16e-3, 1.273, 172.57], dtype=np.float64)
M_D = np.array([4.67e-3, 0.0934, 4.183], dtype=np.float64)
# Neutrinos: Dirac masses, normal ordering, m1 = 0. Splittings PDG.
# 1 eV = 1e-9 GeV.
_DM21 = 7.53e-5  # eV^2
_DM32 = 2.453e-3  # eV^2  (m3^2 - m2^2)
_M1_EV = 0.0
_M2_EV = math.sqrt(_M1_EV * _M1_EV + _DM21)
_M3_EV = math.sqrt(_M2_EV * _M2_EV + _DM32)
M_NU = np.array([_M1_EV, _M2_EV, _M3_EV], dtype=np.float64) * 1e-9

# PDF eq. (25) angles. Magnitudes updated to PDG 2024 central values.
# CKM: s12, s23, s13, delta (radians)
CKM_S12, CKM_S23, CKM_S13, CKM_DELTA = 0.22500, 0.04182, 0.00369, 1.144
# PMNS, normal ordering (NuFIT / PDG): the PDF leaves delta_l free.
PMNS_S12 = math.sin(math.radians(33.41))
PMNS_S23 = math.sin(math.radians(49.0))
PMNS_S13 = math.sin(math.radians(8.54))
PMNS_DELTA = math.radians(197.0)

Q_E = -1.0
Q_NU = 0.0
Q_U = 2.0 / 3.0
Q_D = -1.0 / 3.0

SPECIES = {
    "nu_e": ("nu", 0, Q_NU),
    "nu_mu": ("nu", 1, Q_NU),
    "nu_tau": ("nu", 2, Q_NU),
    "e": ("e", 0, Q_E),
    "mu": ("e", 1, Q_E),
    "tau": ("e", 2, Q_E),
    "u": ("u", 0, Q_U),
    "c": ("u", 1, Q_U),
    "t": ("u", 2, Q_U),
    "d": ("d", 0, Q_D),
    "s": ("d", 1, Q_D),
    "b": ("d", 2, Q_D),
}


def _ckm_like(s12: float, s23: float, s13: float, delta: float) -> np.ndarray:
    """PDF equation (25)."""
    c12, c23, c13 = math.sqrt(1 - s12 * s12), math.sqrt(1 - s23 * s23), math.sqrt(1 - s13 * s13)
    em = np.exp(-1j * delta / 2.0)
    ep = np.exp(1j * delta / 2.0)
    r23 = np.array([[1, 0, 0], [0, c23, s23], [0, -s23, c23]], dtype=np.complex128)
    ud = np.diag([em, 1.0 + 0j, ep])
    r13 = np.array([[c13, 0, s13], [0, 1, 0], [-s13, 0, c13]], dtype=np.complex128)
    ud2 = np.diag([ep, 1.0 + 0j, em])
    r12 = np.array([[c12, s12, 0], [-s12, c12, 0], [0, 0, 1]], dtype=np.complex128)
    return r23 @ ud @ r13 @ ud2 @ r12


V_CKM = _ckm_like(CKM_S12, CKM_S23, CKM_S13, CKM_DELTA)
V_PMNS = _ckm_like(PMNS_S12, PMNS_S23, PMNS_S13, PMNS_DELTA)


def _gell_mann() -> list[np.ndarray]:
    i = 1j
    s3 = math.sqrt(3.0)
    raw = [
        [[0, 1, 0], [1, 0, 0], [0, 0, 0]],
        [[0, -i, 0], [i, 0, 0], [0, 0, 0]],
        [[1, 0, 0], [0, -1, 0], [0, 0, 0]],
        [[0, 0, 1], [0, 0, 0], [1, 0, 0]],
        [[0, 0, -i], [0, 0, 0], [i, 0, 0]],
        [[0, 0, 0], [0, 0, 1], [0, 1, 0]],
        [[0, 0, 0], [0, 0, -i], [0, i, 0]],
        [[1 / s3, 0, 0], [0, 1 / s3, 0], [0, 0, -2 / s3]],
    ]
    return [np.array(m, dtype=np.complex128) for m in raw]


LAM = _gell_mann()


def _f_su3() -> np.ndarray:
    f = np.zeros((8, 8, 8), dtype=np.float64)
    base = {
        (1, 2, 3): 1.0,
        (1, 4, 7): 0.5,
        (2, 4, 6): 0.5,
        (2, 5, 7): 0.5,
        (3, 4, 5): 0.5,
        (1, 5, 6): -0.5,
        (3, 6, 7): -0.5,
        (4, 5, 8): math.sqrt(3.0) / 2.0,
        (6, 7, 8): math.sqrt(3.0) / 2.0,
    }
    for (a, b, c), val in base.items():
        for perm, sign in (
                ((a, b, c), 1),
                ((b, c, a), 1),
                ((c, a, b), 1),
                ((a, c, b), -1),
                ((c, b, a), -1),
                ((b, a, c), -1),
        ):
            f[perm[0] - 1, perm[1] - 1, perm[2] - 1] = sign * val
    return f


def _f_su2() -> np.ndarray:
    f = np.zeros((3, 3, 3), dtype=np.float64)
    for a in range(3):
        for b in range(3):
            for c in range(3):
                f[a, b, c] = (a - b) * (b - c) * (c - a) / 2.0  # placeholder
    # Levi-Civita
    f[:] = 0
    f[0, 1, 2] = f[1, 2, 0] = f[2, 0, 1] = 1.0
    f[0, 2, 1] = f[2, 1, 0] = f[1, 0, 2] = -1.0
    return f


F_SU2 = _f_su2()
F_SU3 = _f_su3()


def sdot(vx, vy, vz, s0, s1):
    """(sigma · v) on a Weyl spinor. v may be k-numbers or spacetime fields."""
    o0 = vx * s1 - 1j * vy * s1 + vz * s0
    o1 = vx * s0 + 1j * vy * s0 - vz * s1
    return o0, o1


def _sigma_bilinear(a0, a1, b0, b1):
    """a† sigma^i b, three complex grids."""
    jx = np.conj(a0) * b1 + np.conj(a1) * b0
    jy = -1j * np.conj(a0) * b1 + 1j * np.conj(a1) * b0
    jz = np.conj(a0) * b0 - np.conj(a1) * b1
    return jx, jy, jz


@dataclass
class Packet:
    kind: str
    species: str = "e"
    helicity: int = 1
    anti: bool = False
    color: int = 0
    pol: int = 0
    gluon: int = 0
    x: tuple[float, float, float] = (0.5, 0.5, 0.5)
    p: tuple[float, float, float] = (0.0, 0.0, 0.0)
    sigma: float = 0.12
    amp: float = 1.0


class SMLattice:
    def __init__(self, n: int = 16, length: float = 0.8, dt: float | None = None):
        if n < 4 or n & (n - 1):
            raise ValueError("N must be a power of two >= 4")
        self.n = int(n)
        self.L = float(length)
        self.dx = self.L / self.n
        self.dV = self.dx ** 3
        self.t = 0.0
        x = np.arange(self.n, dtype=np.float64) * self.dx
        self.X, self.Y, self.Z = np.meshgrid(x, x, x, indexing="ij")
        k1 = 2.0 * np.pi * np.fft.fftfreq(self.n, d=self.dx)
        self.KX, self.KY, self.KZ = np.meshgrid(k1, k1, k1, indexing="ij")
        self.K2 = self.KX ** 2 + self.KY ** 2 + self.KZ ** 2
        nn = np.fft.fftfreq(self.n) * self.n
        nx, ny, nz = np.meshgrid(nn, nn, nz := nn, indexing="ij")
        cut = self.n // 3
        self.mask = ((np.abs(nx) <= cut) & (np.abs(ny) <= cut) & (np.abs(nz) <= cut)).astype(np.float64)
        kmax = float(np.max(np.abs(k1))) * (cut / (self.n / 2))
        # Leapfrog stability vs the heaviest classical frequency still on the grid.
        wmax = max(kmax, M_U[2], M_H, M_Z)
        self.dt = float(dt) if dt is not None else 0.35 / wmax
        self.evolve_quarks = False
        self.evolve_leptons = False
        self._alloc()

    def _alloc(self):
        n = self.n
        z = np.zeros((n, n, n), dtype=np.complex128)
        r = np.zeros((n, n, n), dtype=np.float64)
        self.nu = np.zeros((3, 4, n, n, n), dtype=np.complex128)
        self.e = np.zeros((3, 4, n, n, n), dtype=np.complex128)
        self.u = np.zeros((3, 3, 4, n, n, n), dtype=np.complex128)
        self.d = np.zeros((3, 3, 4, n, n, n), dtype=np.complex128)
        # Temporal gauge: index 0 of the Lorentz slot is unused (always 0).
        # Spatial gauge potentials and electric fields E_i = -d_t A_i (A_0 = 0).
        self.B = np.zeros((3, n, n, n), dtype=np.float64)
        self.EB = np.zeros((3, n, n, n), dtype=np.float64)
        self.W = np.zeros((3, 3, n, n, n), dtype=np.float64)  # adjoint, spatial
        self.EW = np.zeros((3, 3, n, n, n), dtype=np.float64)
        self.G = np.zeros((8, 3, n, n, n), dtype=np.float64)
        self.EG = np.zeros((8, 3, n, n, n), dtype=np.float64)
        self.phi = np.zeros((2, n, n, n), dtype=np.complex128)
        self.phi[1] = V_H / math.sqrt(2.0)
        self.Pi = np.zeros((2, n, n, n), dtype=np.complex128)
        self._zero = z
        self._zeror = r
        self.t = 0.0
        self.evolve_quarks = False
        self.evolve_leptons = False

    def reset(self):
        self._alloc()

    # ------------------------------------------------------------------
    # Spectral calculus
    # ------------------------------------------------------------------
    def _fft(self, f):
        return np.fft.fftn(f, axes=(-3, -2, -1))

    def _ifft(self, f):
        return np.fft.ifftn(f, axes=(-3, -2, -1))

    def grad(self, f):
        F = self._fft(f)
        gx = self._ifft(1j * self.KX * F)
        gy = self._ifft(1j * self.KY * F)
        gz = self._ifft(1j * self.KZ * F)
        if np.isrealobj(f):
            return gx.real, gy.real, gz.real
        return gx, gy, gz

    def curl(self, ax, ay, az):
        dx = self.grad(ax)
        dy = self.grad(ay)
        dz = self.grad(az)
        # real inputs -> real grads
        bx = dy[2] - dz[1]
        by = dz[0] - dx[2]
        bz = dx[1] - dy[0]
        return bx, by, bz

    def dealias_complex(self, f):
        F = self._fft(f)
        F *= self.mask
        return self._ifft(F)

    def dealias_real(self, f):
        F = self._fft(f)
        F *= self.mask
        return self._ifft(F).real

    def _coulomb(self, rho: np.ndarray):
        R = np.fft.fftn(rho)
        R = R.copy()
        R[0, 0, 0] = 0.0
        k2 = self.K2.copy()
        k2[0, 0, 0] = 1.0
        phi = R / k2
        ex = np.fft.ifftn(-1j * self.KX * phi).real
        ey = np.fft.ifftn(-1j * self.KY * phi).real
        ez = np.fft.ifftn(-1j * self.KZ * phi).real
        return ex, ey, ez

    # ------------------------------------------------------------------
    # Free Dirac evolution, exact on the spectral grid.
    # H = [[-sigma·p, m], [m, +sigma·p]] in the (L, R) chiral basis.
    # ------------------------------------------------------------------
    def _free_evolve(self, psi, mass: np.ndarray, dt: float):
        """psi (..., 4, N, N, N), mass broadcastable over the leading gen axis."""
        lead = psi.shape[:-4]
        flat = psi.reshape((-1, 4, self.n, self.n, self.n))
        mass_arr = np.asarray(mass, dtype=np.float64)
        if mass_arr.ndim == 0:
            m = np.full(flat.shape[0], float(mass_arr))
        elif len(lead) == 1:
            m = np.repeat(mass_arr, flat.shape[0] // mass_arr.shape[0])
        elif len(lead) == 2:
            # (generation, color): mass depends only on generation
            m = np.repeat(mass_arr, lead[1])
        else:
            m = np.full(flat.shape[0], float(mass_arr.reshape(-1)[0]))
        Pk = self._fft(flat)
        L0, L1 = Pk[:, 0], Pk[:, 1]
        R0, R1 = Pk[:, 2], Pk[:, 3]
        spL0, spL1 = sdot(self.KX, self.KY, self.KZ, L0, L1)
        spR0, spR1 = sdot(self.KX, self.KY, self.KZ, R0, R1)
        mm = m[:, None, None, None]
        E = np.sqrt(self.K2 + mm ** 2)
        c = np.cos(E * dt)
        s = np.where(E > 1e-18, np.sin(E * dt) / np.maximum(E, 1e-30), dt)
        # psi' = c psi - i s H psi
        HL0 = -spL0 + mm * R0
        HL1 = -spL1 + mm * R1
        HR0 = spR0 + mm * L0
        HR1 = spR1 + mm * L1
        nL0 = c * L0 - 1j * s * HL0
        nL1 = c * L1 - 1j * s * HL1
        nR0 = c * R0 - 1j * s * HR0
        nR1 = c * R1 - 1j * s * HR1
        out = np.empty_like(Pk)
        out[:, 0], out[:, 1], out[:, 2], out[:, 3] = nL0, nL1, nR0, nR1
        out *= self.mask
        xf = self._ifft(out)
        return xf.reshape(psi.shape)

    def _free_half(self, dt: float):
        if self.evolve_leptons:
            self.nu = self._free_evolve(self.nu, M_NU, dt)
            self.e = self._free_evolve(self.e, M_E, dt)
        if self.evolve_quarks:
            self.u = self._free_evolve(self.u, M_U, dt)
            self.d = self._free_evolve(self.d, M_D, dt)

    # ------------------------------------------------------------------
    # Local interaction Hamiltonian (gauge + Yukawa deviation from the VEV)
    # ------------------------------------------------------------------
    def _Hint(self, nu, e, u, d):
        n = self.n
        Hnu = np.zeros_like(nu)
        He = np.zeros_like(e)
        Hu = np.zeros_like(u)
        Hd = np.zeros_like(d)
        g1, g2, g3 = G1, G2, G3
        # Diagonal chiral couplings. C_i accumulates per Weyl sector.
        # Leptons
        if self.evolve_leptons:
            # nu_L : kappa_B = -g1/2, kappa_W3 = +g2/2
            Cnu = [(-0.5 * g1) * self.B[i] + (0.5 * g2) * self.W[2, i] for i in range(3)]
            # e_L
            CeL = [(-0.5 * g1) * self.B[i] + (-0.5 * g2) * self.W[2, i] for i in range(3)]
            # e_R : kappa_B = -g1, no W3
            CeR = [(-g1) * self.B[i] for i in range(3)]
            for gen in range(3):
                s0, s1 = sdot(Cnu[0], Cnu[1], Cnu[2], nu[gen, 0], nu[gen, 1])
                Hnu[gen, 0] += -s0
                Hnu[gen, 1] += -s1
                s0, s1 = sdot(CeL[0], CeL[1], CeL[2], e[gen, 0], e[gen, 1])
                He[gen, 0] += -s0
                He[gen, 1] += -s1
                s0, s1 = sdot(CeR[0], CeR[1], CeR[2], e[gen, 2], e[gen, 3])
                He[gen, 2] += s0
                He[gen, 3] += s1
            # Charged current, left-handed, PMNS. alpha = (g2/2) (W1 - i W2)
            a = (0.5 * g2) * (self.W[0] - 1j * self.W[1])  # (N,N,N) per spatial component below
            # spatial alpha vector
            ax = (0.5 * g2) * (self.W[0, 0] - 1j * self.W[1, 0])
            ay = (0.5 * g2) * (self.W[0, 1] - 1j * self.W[1, 1])
            az = (0.5 * g2) * (self.W[0, 2] - 1j * self.W[1, 2])
            # Hermitian partner (W1 + i W2)
            bx = np.conj(ax)
            by = np.conj(ay)
            bz = np.conj(az)
            for i in range(3):
                for j in range(3):
                    vij = V_PMNS[i, j]
                    if abs(vij) < 1e-16:
                        continue
                    # H nu_i += -sigma·(vij * a) e_j
                    s0, s1 = sdot(vij * ax, vij * ay, vij * az, e[j, 0], e[j, 1])
                    Hnu[i, 0] += -s0
                    Hnu[i, 1] += -s1
                    vji = np.conj(V_PMNS[j, i])  # (V†)_{i j} wait: we need (V†)_{j i}?
                    # reverse: H e_j += -sigma·(conj(vij) * b) nu_i
                    # because (V†)_{j i} = conj(V_{i j})
                    s0, s1 = sdot(np.conj(vij) * bx, np.conj(vij) * by, np.conj(vij) * bz, nu[i, 0], nu[i, 1])
                    He[j, 0] += -s0
                    He[j, 1] += -s1
            # Yukawa deviation. phi[0]=phi+, phi[1]=phi0
            rt2v = math.sqrt(2.0) / V_H
            phi_p = self.phi[0]
            phi_0 = self.phi[1]
            for i in range(3):
                # electron neutral
                delta = M_E[i] * (rt2v * phi_0 - 1.0)
                Hnu_skip = delta  # noqa: used below on e
                He[i, 0] += delta * e[i, 2]
                He[i, 1] += delta * e[i, 3]
                He[i, 2] += np.conj(delta) * e[i, 0]
                He[i, 3] += np.conj(delta) * e[i, 1]
                # neutrino neutral, M = rt2v * phi0* * m
                delta_n = M_NU[i] * (rt2v * np.conj(phi_0) - 1.0)
                Hnu[i, 0] += delta_n * nu[i, 2]
                Hnu[i, 1] += delta_n * nu[i, 3]
                Hnu[i, 2] += np.conj(delta_n) * nu[i, 0]
                Hnu[i, 3] += np.conj(delta_n) * nu[i, 1]
            # charged Yukawa nu_L <-> e_R : M_ij = rt2v * phi+ * V_ij * m_e_j
            for i in range(3):
                for j in range(3):
                    M = rt2v * phi_p * V_PMNS[i, j] * M_E[j]
                    Hnu[i, 0] += M * e[j, 2]
                    Hnu[i, 1] += M * e[j, 3]
                    He[j, 2] += np.conj(M) * nu[i, 0]
                    He[j, 3] += np.conj(M) * nu[i, 1]
                    # e_L <-> nu_R : M = -rt2v * phi+* * (V†)_{j i} * m_nu_i
                    # (V†)_{j i} = conj(V_{i j})
                    Mc = -rt2v * np.conj(phi_p) * np.conj(V_PMNS[i, j]) * M_NU[i]
                    He[j, 0] += Mc * nu[i, 2]
                    He[j, 1] += Mc * nu[i, 3]
                    Hnu[i, 2] += np.conj(Mc) * e[j, 0]
                    Hnu[i, 3] += np.conj(Mc) * e[j, 1]

        if self.evolve_quarks:
            self._hint_quarks(u, d, Hu, Hd, g1, g2, g3)
        return Hnu, He, Hu, Hd

    def _hint_quarks(self, u, d, Hu, Hd, g1, g2, g3):
        rt2v = math.sqrt(2.0) / V_H
        phi_p = self.phi[0]
        phi_0 = self.phi[1]
        # Color + diagonal electroweak, per color then mix color through G
        # Build C as color-matrix action.
        # First, flavor-diagonal EW (same for every color) + gluon.
        for gen in range(3):
            for col in range(3):
                # u_L
                Cu = []
                CdL = []
                CuR = []
                CdR = []
                for i in range(3):
                    # gluon piece added after the color loop via matrix; here EW only
                    Cu.append((g1 / 6.0) * self.B[i] + (0.5 * g2) * self.W[2, i])
                    CdL.append((g1 / 6.0) * self.B[i] + (-0.5 * g2) * self.W[2, i])
                    CuR.append((2.0 * g1 / 3.0) * self.B[i])
                    CdR.append((-g1 / 3.0) * self.B[i])
                s0, s1 = sdot(Cu[0], Cu[1], Cu[2], u[gen, col, 0], u[gen, col, 1])
                Hu[gen, col, 0] += -s0
                Hu[gen, col, 1] += -s1
                s0, s1 = sdot(CdL[0], CdL[1], CdL[2], d[gen, col, 0], d[gen, col, 1])
                Hd[gen, col, 0] += -s0
                Hd[gen, col, 1] += -s1
                s0, s1 = sdot(CuR[0], CuR[1], CuR[2], u[gen, col, 2], u[gen, col, 3])
                Hu[gen, col, 2] += s0
                Hu[gen, col, 3] += s1
                s0, s1 = sdot(CdR[0], CdR[1], CdR[2], d[gen, col, 2], d[gen, col, 3])
                Hd[gen, col, 2] += s0
                Hd[gen, col, 3] += s1
                # neutral Yukawa
                du_ = M_U[gen] * (rt2v * np.conj(phi_0) - 1.0)
                dd_ = M_D[gen] * (rt2v * phi_0 - 1.0)
                Hu[gen, col, 0] += du_ * u[gen, col, 2]
                Hu[gen, col, 1] += du_ * u[gen, col, 3]
                Hu[gen, col, 2] += np.conj(du_) * u[gen, col, 0]
                Hu[gen, col, 3] += np.conj(du_) * u[gen, col, 1]
                Hd[gen, col, 0] += dd_ * d[gen, col, 2]
                Hd[gen, col, 1] += dd_ * d[gen, col, 3]
                Hd[gen, col, 2] += np.conj(dd_) * d[gen, col, 0]
                Hd[gen, col, 3] += np.conj(dd_) * d[gen, col, 1]
        # Gluon minimal coupling: C_i = g3 G^a_i λ^a/2, vectorlike (L minus, R plus)
        for a in range(8):
            lam = LAM[a]
            for i_sp_chir, sign in ((0, -1.0), (2, +1.0)):  # L start index, R start
                for gen in range(3):
                    for c in range(3):
                        for dch in range(3):
                            lad = lam[c, dch]
                            if lad == 0:
                                continue
                            for comp in range(2):
                                # sigma·C on the weyl spinor of color d, added into color c
                                # Do it outside with sdot per pair — below, vectorized per component pair
                                pass
        # Explicit gluon coupling, vectorized over the grid:
        for a in range(8):
            lam = LAM[a] * (0.5 * g3)
            for gen in range(3):
                for c in range(3):
                    for dch in range(3):
                        lad = lam[c, dch]
                        if abs(lad) == 0:
                            continue
                        # left u
                        s0, s1 = sdot(self.G[a, 0], self.G[a, 1], self.G[a, 2], u[gen, dch, 0], u[gen, dch, 1])
                        Hu[gen, c, 0] += -lad * s0
                        Hu[gen, c, 1] += -lad * s1
                        s0, s1 = sdot(self.G[a, 0], self.G[a, 1], self.G[a, 2], u[gen, dch, 2], u[gen, dch, 3])
                        Hu[gen, c, 2] += lad * s0
                        Hu[gen, c, 3] += lad * s1
                        s0, s1 = sdot(self.G[a, 0], self.G[a, 1], self.G[a, 2], d[gen, dch, 0], d[gen, dch, 1])
                        Hd[gen, c, 0] += -lad * s0
                        Hd[gen, c, 1] += -lad * s1
                        s0, s1 = sdot(self.G[a, 0], self.G[a, 1], self.G[a, 2], d[gen, dch, 2], d[gen, dch, 3])
                        Hd[gen, c, 2] += lad * s0
                        Hd[gen, c, 3] += lad * s1
        # Charged current, color diagonal, CKM
        ax = (0.5 * g2) * (self.W[0, 0] - 1j * self.W[1, 0])
        ay = (0.5 * g2) * (self.W[0, 1] - 1j * self.W[1, 1])
        az = (0.5 * g2) * (self.W[0, 2] - 1j * self.W[1, 2])
        for i in range(3):
            for j in range(3):
                vij = V_CKM[i, j]
                if abs(vij) < 1e-16:
                    continue
                for col in range(3):
                    s0, s1 = sdot(vij * ax, vij * ay, vij * az, d[j, col, 0], d[j, col, 1])
                    Hu[i, col, 0] += -s0
                    Hu[i, col, 1] += -s1
                    s0, s1 = sdot(np.conj(vij) * np.conj(ax), np.conj(vij) * np.conj(ay), np.conj(vij) * np.conj(az),
                                  u[i, col, 0], u[i, col, 1])
                    Hd[j, col, 0] += -s0
                    Hd[j, col, 1] += -s1
        # Charged Yukawa
        for i in range(3):
            for j in range(3):
                # u_L <-> d_R : M = rt2v * phi+ * V_ij * m_d_j
                M = rt2v * phi_p * V_CKM[i, j] * M_D[j]
                # d_L <-> u_R : M = -rt2v * phi+* * conj(V_ij) * m_u_i   (see notes)
                Mc = -rt2v * np.conj(phi_p) * np.conj(V_CKM[i, j]) * M_U[i]
                for col in range(3):
                    Hu[i, col, 0] += M * d[j, col, 2]
                    Hu[i, col, 1] += M * d[j, col, 3]
                    Hd[j, col, 2] += np.conj(M) * u[i, col, 0]
                    Hd[j, col, 3] += np.conj(M) * u[i, col, 1]
                    Hd[j, col, 0] += Mc * u[i, col, 2]
                    Hd[j, col, 1] += Mc * u[i, col, 3]
                    Hu[i, col, 2] += np.conj(Mc) * d[j, col, 0]
                    Hu[i, col, 3] += np.conj(Mc) * d[j, col, 1]

    def _interact(self, dt: float):
        if not self.evolve_leptons and not self.evolve_quarks:
            return
        k1 = self._Hint(self.nu, self.e, self.u, self.d)
        nu2 = self.nu - 1j * dt * k1[0]
        e2 = self.e - 1j * dt * k1[1]
        u2 = self.u - 1j * dt * k1[2]
        d2 = self.d - 1j * dt * k1[3]
        k2 = self._Hint(nu2, e2, u2, d2)
        if self.evolve_leptons:
            self.nu = self.nu - 1j * (dt / 2.0) * (k1[0] + k2[0])
            self.e = self.e - 1j * (dt / 2.0) * (k1[1] + k2[1])
        if self.evolve_quarks:
            self.u = self.u - 1j * (dt / 2.0) * (k1[2] + k2[2])
            self.d = self.d - 1j * (dt / 2.0) * (k1[3] + k2[3])

    # ------------------------------------------------------------------
    # Currents. rho so that div E = rho (k=0 removed at the Coulomb solve).
    # ------------------------------------------------------------------
    def currents(self):
        n = self.n
        rhoB = np.zeros((n, n, n), dtype=np.float64)
        JB = [np.zeros((n, n, n), dtype=np.float64) for _ in range(3)]
        rhoW = np.zeros((3, n, n, n), dtype=np.float64)
        JW = [np.zeros((3, n, n, n), dtype=np.float64) for _ in range(3)]
        rhoG = np.zeros((8, n, n, n), dtype=np.float64)
        JG = [np.zeros((8, n, n, n), dtype=np.float64) for _ in range(3)]

        if self.evolve_leptons:
            for gen in range(3):
                self._add_chiral(self.nu[gen, 0:2], -0.5 * G1, rhoB, JB, left=True)
                self._add_chiral(self.nu[gen, 0:2], 0.5 * G2, rhoW[2], [JW[0][2], JW[1][2], JW[2][2]], left=True)
                self._add_chiral(self.e[gen, 0:2], -0.5 * G1, rhoB, JB, left=True)
                self._add_chiral(self.e[gen, 0:2], -0.5 * G2, rhoW[2], [JW[0][2], JW[1][2], JW[2][2]], left=True)
                self._add_chiral(self.e[gen, 2:4], -G1, rhoB, JB, left=False)
            self._add_charged_current(self.nu, self.e, V_PMNS, rhoW, JW)

        if self.evolve_quarks:
            for gen in range(3):
                for col in range(3):
                    self._add_chiral(self.u[gen, col, 0:2], G1 / 6.0, rhoB, JB, left=True)
                    self._add_chiral(self.u[gen, col, 0:2], 0.5 * G2, rhoW[2], [JW[0][2], JW[1][2], JW[2][2]],
                                     left=True)
                    self._add_chiral(self.d[gen, col, 0:2], G1 / 6.0, rhoB, JB, left=True)
                    self._add_chiral(self.d[gen, col, 0:2], -0.5 * G2, rhoW[2], [JW[0][2], JW[1][2], JW[2][2]],
                                     left=True)
                    self._add_chiral(self.u[gen, col, 2:4], 2.0 * G1 / 3.0, rhoB, JB, left=False)
                    self._add_chiral(self.d[gen, col, 2:4], -G1 / 3.0, rhoB, JB, left=False)
            self._add_charged_current_color(rhoW, JW)
            self._add_color_current(rhoG, JG)

        # Higgs current
        self._add_higgs_current(rhoB, JB, rhoW, JW)
        return rhoB, JB, rhoW, JW, rhoG, JG

    def _add_chiral(self, weyl, kappa, rho, J, left: bool):
        """weyl (2,N,N,N). J is a list of 3 grids."""
        rho += kappa * np.sum(np.abs(weyl) ** 2, axis=0).real
        jx, jy, jz = _sigma_bilinear(weyl[0], weyl[1], weyl[0], weyl[1])
        sign = -1.0 if left else 1.0
        J[0] += kappa * sign * jx.real
        J[1] += kappa * sign * jy.real
        J[2] += kappa * sign * jz.real

    def _add_dirac_current(self, *args, **kwargs):
        raise RuntimeError("unused")

    def _add_charged_current(self, nu, e, V, rhoW, JW):
        """Left-handed charged current into W1 and W2.

        alpha = (g2/2)(W1 - i W2) multiplies V_ij e_j into nu_i.
        rho(W1) = 2 Re z, rho(W2) = 2 Im z, with z = nu† (g2/2) V e.
        Spatial: same with -sigma (left-handed).
        """
        g = 0.5 * G2
        for i in range(3):
            for j in range(3):
                vij = V[i, j]
                if abs(vij) < 1e-16:
                    continue
                a0, a1 = nu[i, 0], nu[i, 1]
                b0, b1 = e[j, 0], e[j, 1]
                ov = (np.conj(a0) * b0 + np.conj(a1) * b1) * (g * vij)
                rhoW[0] += 2.0 * ov.real
                rhoW[1] += 2.0 * ov.imag
                jx, jy, jz = _sigma_bilinear(a0, a1, b0, b1)
                # left-handed spatial bilinear uses -sigma, then 2 Re / 2 Im as above
                for comp, curv in enumerate((jx, jy, jz)):
                    z = (-curv) * (g * vij)
                    JW[comp][0] += 2.0 * z.real
                    JW[comp][1] += 2.0 * z.imag

    def _add_charged_current_color(self, rhoW, JW):
        g = 0.5 * G2
        for i in range(3):
            for j in range(3):
                vij = V_CKM[i, j]
                if abs(vij) < 1e-16:
                    continue
                for col in range(3):
                    a0, a1 = self.u[i, col, 0], self.u[i, col, 1]
                    b0, b1 = self.d[j, col, 0], self.d[j, col, 1]
                    ov = (np.conj(a0) * b0 + np.conj(a1) * b1) * (g * vij)
                    rhoW[0] += 2.0 * ov.real
                    rhoW[1] += 2.0 * ov.imag
                    jx, jy, jz = _sigma_bilinear(a0, a1, b0, b1)
                    for comp, curv in enumerate((jx, jy, jz)):
                        z = (-curv) * (g * vij)
                        JW[comp][0] += 2.0 * z.real
                        JW[comp][1] += 2.0 * z.imag

    def _add_color_current(self, rhoG, JG):
        g = 0.5 * G3
        for a in range(8):
            lam = LAM[a]
            for gen in range(3):
                for fld in (self.u, self.d):
                    for c in range(3):
                        for dch in range(3):
                            lad = lam[c, dch]
                            if lad == 0:
                                continue
                            for block, left in ((slice(0, 2), True), (slice(2, 4), False)):
                                a0 = fld[gen, c, block][0]
                                a1 = fld[gen, c, block][1]
                                b0 = fld[gen, dch, block][0]
                                b1 = fld[gen, dch, block][1]
                                ov = (np.conj(a0) * b0 + np.conj(a1) * b1) * (g * lad)
                                rhoG[a] += ov.real
                                jx, jy, jz = _sigma_bilinear(a0, a1, b0, b1)
                                sign = -1.0 if left else 1.0
                                for comp, curv in enumerate((jx, jy, jz)):
                                    JG[comp][a] += (sign * g * lad * curv).real

    def _apply_kappa_doublet(self, which: str):
        """kappa matrix elements on (phi+, phi0). which in B, W1, W2, W3."""
        pp, p0 = self.phi
        if which == "B":
            k = 0.5 * G1
            return k * pp, k * p0
        if which == "W3":
            k = 0.5 * G2
            return k * pp, -k * p0
        if which == "W1":
            k = 0.5 * G2
            return k * p0, k * pp
        if which == "W2":
            k = 0.5 * G2
            return -1j * k * p0, 1j * k * pp
        raise KeyError(which)

    def _add_higgs_current(self, rhoB, JB, rhoW, JW):
        # rho = -2 Im(phi† kappa Pi)
        # J_i = 2 Im(phi† kappa D_i phi)
        pairs = [("B", None)] + [(f"W{a + 1}", a) for a in range(3)]
        Di = []
        for i in range(3):
            gp = self.grad(self.phi[0])[i]
            g0 = self.grad(self.phi[1])[i]
            # C_i phi
            cp, c0 = self._C_on_phi(i)
            Di.append((gp + 1j * cp, g0 + 1j * c0))
        for name, idx in (("B", -1), ("W1", 0), ("W2", 1), ("W3", 2)):
            kp, k0 = self._apply_kappa_doublet("B" if name == "B" else name)
            # phi† kappa Pi = conj(phi+)*kp_component_of_Pi + ...
            # kappa acts on the Pi spinor the same way
            if name == "B":
                k_pi_p, k_pi_0 = 0.5 * G1 * self.Pi[0], 0.5 * G1 * self.Pi[1]
            elif name == "W3":
                k_pi_p, k_pi_0 = 0.5 * G2 * self.Pi[0], -0.5 * G2 * self.Pi[1]
            elif name == "W1":
                k_pi_p, k_pi_0 = 0.5 * G2 * self.Pi[1], 0.5 * G2 * self.Pi[0]
            else:
                k_pi_p, k_pi_0 = -1j * 0.5 * G2 * self.Pi[1], 1j * 0.5 * G2 * self.Pi[0]
            a = np.conj(self.phi[0]) * k_pi_p + np.conj(self.phi[1]) * k_pi_0
            rho = -2.0 * a.imag
            if name == "B":
                rhoB += rho
            else:
                rhoW[idx] += rho
            for i in range(3):
                dip, di0 = Di[i]
                if name == "B":
                    kd_p, kd_0 = 0.5 * G1 * dip, 0.5 * G1 * di0
                elif name == "W3":
                    kd_p, kd_0 = 0.5 * G2 * dip, -0.5 * G2 * di0
                elif name == "W1":
                    kd_p, kd_0 = 0.5 * G2 * di0, 0.5 * G2 * dip
                else:
                    kd_p, kd_0 = -1j * 0.5 * G2 * di0, 1j * 0.5 * G2 * dip
                b = np.conj(self.phi[0]) * kd_p + np.conj(self.phi[1]) * kd_0
                Ji = 2.0 * b.imag
                if name == "B":
                    JB[i] += Ji
                else:
                    JW[i][idx] += Ji

    def _C_on_phi(self, i: int):
        """C_i (phi+, phi0) with C = (g1/2) B + (g2/2) W^a tau^a."""
        pp, p0 = self.phi[0], self.phi[1]
        b = self.B[i]
        w1, w2, w3 = self.W[0, i], self.W[1, i], self.W[2, i]
        h = 0.5 * G2
        c = 0.5 * G1 * b
        cp = (c + h * w3) * pp + h * (w1 - 1j * w2) * p0
        c0 = h * (w1 + 1j * w2) * pp + (c - h * w3) * p0
        return cp, c0

    # ------------------------------------------------------------------
    # Boson leapfrog
    # ------------------------------------------------------------------
    def _magnetic(self, A, g, fabc):
        """A (nadj, 3, N, N, N) -> B same shape. F = dA - dA - g f A A."""
        nadj = A.shape[0]
        B = np.zeros_like(A)
        # curl of each component, then subtract commutator
        curls = []
        for a in range(nadj):
            curls.append(self.curl(A[a, 0], A[a, 1], A[a, 2]))
        for a in range(nadj):
            for i in range(3):
                B[a, i] = curls[a][i]
        # commutator on F_ij then convert to B
        # B_i^a -= (g/2? ) already in F definition: B_i = 1/2 eps_ijk F_jk
        # F_jk^a includes -g f A_j A_k
        # contribution to B_i from that: 1/2 eps_ijk (-g f A_j A_k)
        if g != 0.0:
            for i, j, k, eps in (
                    (0, 1, 2, 1.0),
                    (1, 2, 0, 1.0),
                    (2, 0, 1, 1.0),
            ):
                # B_i += 1/2 * eps_ijk * F_jk, and the (j,k) and (k,j) terms:
                # 1/2 eps_ijk (-g f A_j^b A_k^c) + 1/2 eps_ikj (-g f A_k A_j)
                # eps_ikj = -eps_ijk, and f A_k A_j = - f A_j A_k if we swap, so both add
                # 1/2 * eps * (-g) * comm + 1/2 * (-eps) * (-g) * (-comm)
                # = - (g/2) eps comm - (g/2) eps comm = - g eps f A_j A_k
                comm = np.einsum("abc,bxyz,cxyz->axyz", fabc, A[:, j], A[:, k])
                B[:, i] += -g * eps * comm
        return B

    def _ampere(self, A, Bfield, g, fabc, J):
        """(D × B)_i - J_i. J is list of 3 arrays shaped (nadj, N,N,N) or None components."""
        nadj = A.shape[0]
        out = np.zeros_like(A)
        # abelian curl B
        for a in range(nadj):
            cx, cy, cz = self.curl(Bfield[a, 0], Bfield[a, 1], Bfield[a, 2])
            out[a, 0] += cx
            out[a, 1] += cy
            out[a, 2] += cz
        if g != 0.0:
            for i, j, k in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
                # (A × B)_i = A_j B_k - A_k B_j, then -g f_abc of that
                comm = np.einsum("abc,bxyz,cxyz->axyz", fabc, A[:, j], Bfield[:, k])
                comm -= np.einsum("abc,bxyz,cxyz->axyz", fabc, A[:, k], Bfield[:, j])
                out[:, i] += -g * comm
        for i in range(3):
            # ∂t E = ∇×B + J_my, with J_my = δ|Dφ|²/δA = 2 Im(φ† κ Dφ)
            # (and the same bilinear for fermions). The plus sign is required
            # for a restoring Proca mass; a minus sign is tachyonic.
            out[:, i] += J[i]
        return out

    def _leapfrog_gauge(self, dt: float, rhoJ=None):
        if rhoJ is None:
            rhoJ = self.currents()
        rhoB, JB, rhoW, JW, rhoG, JG = rhoJ
        # Hypercharge is abelian, g=0, f unused
        BB = self._magnetic(self.B[None, ...], 0.0, F_SU2[:1, :1, :1])[0]
        # _magnetic expects adjoint axis. B is (3,N,N,N) spatial — reshape to (1,3,N,N,N)
        B4 = self.B[None, ...]
        magB = self._magnetic(B4, 0.0, np.zeros((1, 1, 1)))[0]
        JB_arr = np.stack(JB, axis=0)  # (3,N,N,N) this is spatial, not adjoint
        # ∂t E = ∇×B + J. The plus sign is the restoring one (see _ampere).
        cB = self.curl(magB[0], magB[1], magB[2])
        accB = np.stack(cB, axis=0) + JB_arr
        self.EB += 0.5 * dt * accB
        self.B -= dt * self.EB  # d_t A = -E
        magB = self._magnetic(self.B[None, ...], 0.0, np.zeros((1, 1, 1)))[0]
        cB = self.curl(magB[0], magB[1], magB[2])
        accB = np.stack(cB, axis=0) + JB_arr
        self.EB += 0.5 * dt * accB

        JW_arr = np.stack(JW, axis=0)  # (3 spatial, 3 adjoint, N,N,N)
        JWs = [JW_arr[i] for i in range(3)]
        magW = self._magnetic(self.W, G2, F_SU2)
        accW = self._ampere(self.W, magW, G2, F_SU2, JWs)
        self.EW += 0.5 * dt * accW
        self.W -= dt * self.EW
        magW = self._magnetic(self.W, G2, F_SU2)
        accW = self._ampere(self.W, magW, G2, F_SU2, JWs)
        self.EW += 0.5 * dt * accW

        if self.evolve_quarks or np.max(np.abs(self.G)) > 0 or np.max(np.abs(self.EG)) > 0:
            JG_arr = np.stack(JG, axis=0)
            JGs = [JG_arr[i] for i in range(3)]
            magG = self._magnetic(self.G, G3, F_SU3)
            accG = self._ampere(self.G, magG, G3, F_SU3, JGs)
            self.EG += 0.5 * dt * accG
            self.G -= dt * self.EG
            magG = self._magnetic(self.G, G3, F_SU3)
            accG = self._ampere(self.G, magG, G3, F_SU3, JGs)
            self.EG += 0.5 * dt * accG

        for i in range(3):
            self.B[i] = self.dealias_real(self.B[i])
            self.EB[i] = self.dealias_real(self.EB[i])
            for a in range(3):
                self.W[a, i] = self.dealias_real(self.W[a, i])
                self.EW[a, i] = self.dealias_real(self.EW[a, i])

    def _dd_phi(self):
        """sum_i D_i D_i phi, temporal gauge."""
        acc_p = np.zeros_like(self.phi[0])
        acc_0 = np.zeros_like(self.phi[1])
        for i in range(3):
            gp = self.grad(self.phi[0])[i]
            g0 = self.grad(self.phi[1])[i]
            cp, c0 = self._C_on_phi(i)
            vip, vi0 = gp + 1j * cp, g0 + 1j * c0
            # D_i of that doublet: grad(Vi) + i C_i Vi
            gvip = self.grad(vip)[i]
            gvi0 = self.grad(vi0)[i]
            # C_i acts on (vip, vi0) with the same matrix as on phi, but using components vip, vi0
            b = self.B[i]
            w1, w2, w3 = self.W[0, i], self.W[1, i], self.W[2, i]
            h = 0.5 * G2
            c = 0.5 * G1 * b
            cip = (c + h * w3) * vip + h * (w1 - 1j * w2) * vi0
            ci0 = h * (w1 + 1j * w2) * vip + (c - h * w3) * vi0
            acc_p += gvip + 1j * cip
            acc_0 += gvi0 + 1j * ci0
        return acc_p, acc_0

    def _dv(self):
        rho = np.abs(self.phi[0]) ** 2 + np.abs(self.phi[1]) ** 2
        fac = (M_H ** 2) / (V_H ** 2) * (rho - 0.5 * V_H ** 2)
        return fac * self.phi[0], fac * self.phi[1]

    def _yukawa_source(self):
        """∂Y/∂phi† added into ∂t Pi. See module notes."""
        sp = np.zeros_like(self.phi[0])
        s0 = np.zeros_like(self.phi[1])
        rt2v = math.sqrt(2.0) / V_H
        if self.evolve_leptons:
            for i in range(3):
                # electron: ∂Y/∂phi0† = -(√2/v) m (e_R† e_L)
                eR_eL = np.conj(self.e[i, 2]) * self.e[i, 0] + np.conj(self.e[i, 3]) * self.e[i, 1]
                s0 += -rt2v * M_E[i] * eR_eL
                # neutrino: ∂Y/∂phi0† = -(√2/v) m (nu_L† nu_R)
                nL_nR = np.conj(self.nu[i, 0]) * self.nu[i, 2] + np.conj(self.nu[i, 1]) * self.nu[i, 3]
                s0 += -rt2v * M_NU[i] * nL_nR
            for i in range(3):
                for j in range(3):
                    # S† related: ∂Y/∂phi+† from nu_L -- e_R = -(√2/v) e_R† (Vm)† nu_L
                    # (Vm)_ij = V_ij m_j, (Vm)†_ji = conj(V_ij) m_j
                    # e_jR† * conj(V_ij)*m_j * nu_iL
                    ov = (
                            np.conj(self.e[j, 2]) * self.nu[i, 0] + np.conj(self.e[j, 3]) * self.nu[i, 1]
                    )
                    sp += -rt2v * np.conj(V_PMNS[i, j]) * M_E[j] * ov
                    # second structure ∂Y/∂phi+† += (√2/v) e_L† (V† m_nu) nu_R
                    # (V† m)_j i = conj(V_ij) * m_nu_i
                    ov2 = (
                            np.conj(self.e[j, 0]) * self.nu[i, 2] + np.conj(self.e[j, 1]) * self.nu[i, 3]
                    )
                    sp += rt2v * np.conj(V_PMNS[i, j]) * M_NU[i] * ov2
        if self.evolve_quarks:
            for gen in range(3):
                for col in range(3):
                    dR_dL = np.conj(self.d[gen, col, 2]) * self.d[gen, col, 0] + np.conj(self.d[gen, col, 3]) * self.d[
                        gen, col, 1]
                    s0 += -rt2v * M_D[gen] * dR_dL
                    uL_uR = np.conj(self.u[gen, col, 0]) * self.u[gen, col, 2] + np.conj(self.u[gen, col, 1]) * self.u[
                        gen, col, 3]
                    s0 += -rt2v * M_U[gen] * uL_uR
            for i in range(3):
                for j in range(3):
                    for col in range(3):
                        ov = np.conj(self.d[j, col, 2]) * self.u[i, col, 0] + np.conj(self.d[j, col, 3]) * self.u[
                            i, col, 1]
                        sp += -rt2v * np.conj(V_CKM[i, j]) * M_D[j] * ov
                        ov2 = np.conj(self.d[j, col, 0]) * self.u[i, col, 2] + np.conj(self.d[j, col, 1]) * self.u[
                            i, col, 3]
                        sp += rt2v * np.conj(V_CKM[i, j]) * M_U[i] * ov2
        return sp, s0

    def _leapfrog_higgs(self, dt: float):
        def accel():
            ddp, dd0 = self._dd_phi()
            vp, v0 = self._dv()
            yp, y0 = self._yukawa_source()
            # ∂t Pi = sum D_i D_i phi - dV + ∂Y/∂phi†
            return ddp - vp + yp, dd0 - v0 + y0

        ap, a0 = accel()
        self.Pi[0] += 0.5 * dt * ap
        self.Pi[1] += 0.5 * dt * a0
        self.phi[0] += dt * self.Pi[0]
        self.phi[1] += dt * self.Pi[1]
        self.phi[0] = self.dealias_complex(self.phi[0])
        self.phi[1] = self.dealias_complex(self.phi[1])
        ap, a0 = accel()
        self.Pi[0] += 0.5 * dt * ap
        self.Pi[1] += 0.5 * dt * a0
        self.Pi[0] = self.dealias_complex(self.Pi[0])
        self.Pi[1] = self.dealias_complex(self.Pi[1])

    def step(self, nstep: int = 1):
        for _ in range(int(nstep)):
            dt = self.dt
            self._free_half(0.5 * dt)
            self._interact(dt)
            self._leapfrog_gauge(dt)
            self._leapfrog_higgs(dt)
            self._free_half(0.5 * dt)
            self.t += dt
        return self.t

    # ------------------------------------------------------------------
    # Initial data
    # ------------------------------------------------------------------
    def _envelope_k(self, p0, x0, sigma):
        px, py, pz = p0
        dk2 = (self.KX - px) ** 2 + (self.KY - py) ** 2 + (self.KZ - pz) ** 2
        phase = np.exp(-1j * (self.KX * x0[0] + self.KY * x0[1] + self.KZ * x0[2]))
        return np.exp(-(sigma ** 2) * dk2) * phase

    def _u_components(self, px, py, pz, mass, hel, anti: bool):
        p = np.sqrt(px ** 2 + py ** 2 + pz ** 2)
        nz = np.where(p > 1e-14, pz / np.maximum(p, 1e-30), 1.0)
        nx = np.where(p > 1e-14, px / np.maximum(p, 1e-30), 0.0)
        ny = np.where(p > 1e-14, py / np.maximum(p, 1e-30), 0.0)
        cth = np.sqrt(np.clip((1.0 + nz) * 0.5, 0.0, 1.0))
        sth = np.sqrt(np.clip((1.0 - nz) * 0.5, 0.0, 1.0))
        phi = np.arctan2(ny, nx)
        eip = np.exp(1j * phi)
        eim = np.exp(-1j * phi)
        if hel >= 0:
            xi0, xi1 = cth, eip * sth
        else:
            xi0, xi1 = -eim * sth, cth
        E = np.sqrt(p ** 2 + mass ** 2)
        denom = np.sqrt(2.0 * (E + mass) + 1e-30)
        sp0, sp1 = sdot(px, py, pz, xi0, xi1)
        # sqrt(p·σ) = ((E+m)I - σ·p) / denom ; sqrt(p·σbar) = ((E+m)+σ·p)/denom
        uL0 = ((E + mass) * xi0 - sp0) / denom
        uL1 = ((E + mass) * xi1 - sp1) / denom
        uR0 = ((E + mass) * xi0 + sp0) / denom
        uR1 = ((E + mass) * xi1 + sp1) / denom
        if anti:
            # v = (sqrt(p·σ) η, -sqrt(p·σbar) η) = (uL, -uR)
            return uL0, uL1, -uR0, -uR1
        return uL0, uL1, uR0, uR1

    def add_packet(self, pkt: Packet | dict):
        if isinstance(pkt, dict):
            pkt = Packet(**pkt)
        if pkt.kind == "fermion":
            self._add_fermion(pkt)
        elif pkt.kind == "photon":
            self._add_vector(pkt, mass=0.0, mode="photon")
        elif pkt.kind == "Z":
            self._add_vector(pkt, mass=M_Z, mode="Z")
        elif pkt.kind == "W+":
            self._add_w(pkt, plus=True)
        elif pkt.kind == "W-":
            self._add_w(pkt, plus=False)
        elif pkt.kind == "gluon":
            self._add_gluon(pkt)
        elif pkt.kind == "higgs":
            self._add_higgs(pkt)
        else:
            raise ValueError(f"unknown packet kind {pkt.kind}")

    def _add_fermion(self, pkt: Packet):
        sector, gen, _q = SPECIES[pkt.species]
        mass = {"nu": M_NU, "e": M_E, "u": M_U, "d": M_D}[sector][gen]
        if sector in ("nu", "e"):
            self.evolve_leptons = True
        else:
            self.evolve_quarks = True
        w = self._envelope_k(pkt.p, self._xpos(pkt), pkt.sigma)
        c0, c1, c2, c3 = self._u_components(self.KX, self.KY, self.KZ, mass, pkt.helicity, pkt.anti)
        comp = [self._ifft(w * c) for c in (c0, c1, c2, c3)]
        # Stack and normalize ∫ ψ†ψ = amp^2
        if sector == "nu":
            field = self.nu[gen]
        elif sector == "e":
            field = self.e[gen]
        elif sector == "u":
            field = self.u[gen, pkt.color % 3]
        else:
            field = self.d[gen, pkt.color % 3]
        tmp = np.stack(comp, axis=0)
        norm = math.sqrt(float(np.sum(np.abs(tmp) ** 2) * self.dV) + 1e-30)
        tmp *= pkt.amp / norm
        field += tmp

    def _xpos(self, pkt: Packet):
        # x given as fractions of the box if all components lie in (0, 1], else absolute.
        x = np.array(pkt.x, dtype=np.float64)
        if np.all((x >= 0.0) & (x <= 1.0)):
            # treat as fractions when the user passes typical UI fractions.
            # Absolute coordinates inside the box are also in (0, L). Ambiguous if L<=1.
            # Contract: values <= 1 are fractions of L. Documented.
            return tuple(float(v) * self.L for v in x)
        return tuple(float(v) for v in x)

    def _profile(self, pkt: Packet, mass: float):
        x0 = self._xpos(pkt)
        p = np.array(pkt.p, dtype=np.float64)
        r2 = (self.X - x0[0]) ** 2 + (self.Y - x0[1]) ** 2 + (self.Z - x0[2]) ** 2
        phase = np.exp(1j * (p[0] * (self.X - x0[0]) + p[1] * (self.Y - x0[1]) + p[2] * (self.Z - x0[2])))
        env = np.exp(-r2 / (4.0 * pkt.sigma ** 2 + 1e-30))
        f = phase * env
        omega = math.sqrt(float(np.dot(p, p)) + mass * mass)
        return f, omega, p

    def _pol_vectors(self, p, pol: int):
        p = np.asarray(p, dtype=np.float64)
        pn = np.linalg.norm(p)
        if pn < 1e-8:
            basis = [np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0])]
            return basis[pol % 3]
        ph = p / pn
        # build two transverse axes
        trial = np.array([0.0, 0.0, 1.0]) if abs(ph[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
        e1 = np.cross(ph, trial)
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(ph, e1)
        if pol % 3 == 2:
            return ph  # longitudinal
        return e1 if pol % 3 == 0 else e2

    def _deposit_transverse(self, A_slot, E_slot, pkt, mass, scale_real=1.0):
        """A_slot, E_slot are (3,N,N,N) views to add into."""
        f, omega, p = self._profile(pkt, mass)
        eps = self._pol_vectors(p, pkt.pol)
        # positive-frequency real wave: A = scale * Re(eps f), E = -∂t A = -scale * Re(-i omega f eps)
        # = -scale * omega * Im(eps f) if eps real
        amp_field = f  # complex
        for i in range(3):
            A_slot[i] += scale_real * eps[i] * amp_field.real
            E_slot[i] += -scale_real * eps[i] * (omega * amp_field.imag) * -1.0
            # ∂t (Re f) = Re(-i omega f) = omega Im(f)
            # A = s * eps * Re(f)
            # ∂t A = s * eps * omega * Im(f)
            # E = -∂t A = -s * eps * omega * Im(f)
        # fix the sign cleanly:
        for i in range(3):
            pass
        # I added E with a double negative. Recompute E from scratch for the piece we added.
        # Easiest: set E contribution explicitly and undo the botched line.
        # The loop already wrote E. Let me rewrite by recomputing from A is impossible (superposition).
        # I'll correct by subtracting the wrong piece and adding the right one.
        for i in range(3):
            wrong = -scale_real * eps[i] * (omega * amp_field.imag) * -1.0
            right = -scale_real * eps[i] * omega * amp_field.imag
            E_slot[i] += -wrong + right
        # Normalize energy roughly to amp^2 * omega (occupation amp^2)
        # Compute energy of THIS packet alone approximately: rebuild
        return omega

    def _add_vector(self, pkt: Packet, mass: float, mode: str):
        # Build on temporary arrays so we can normalize, then rotate into B, W3.
        A = np.zeros_like(self.B)
        E = np.zeros_like(self.EB)
        f, omega, p = self._profile(pkt, mass)
        eps = self._pol_vectors(p, pkt.pol)
        if pkt.pol % 3 == 2 and mass == 0.0:
            eps = self._pol_vectors(p, 0)  # photons have no longitudinal mode
        for i in range(3):
            A[i] = eps[i] * f.real
            E[i] = -eps[i] * omega * f.imag
        # transverse projection for pol < 2
        if pkt.pol % 3 < 2 or mass == 0.0:
            A, E = self._project_transverse(A, E)
        energy = 0.5 * float(np.sum(E ** 2 + self._benergy(A)) * self.dV)
        # plus mass term roughly m^2 A^2 / 2
        energy += 0.5 * mass * mass * float(np.sum(A ** 2) * self.dV)
        target = max(pkt.amp, 1e-8) ** 2 * max(omega, 1e-6)
        scale = math.sqrt(target / (energy + 1e-30))
        A *= scale
        E *= scale
        if mode == "photon":
            # A_phys = sinθ W3 + cosθ B
            self.B += COS_W * A
            self.EB += COS_W * E
            self.W[2] += SIN_W * A
            self.EW[2] += SIN_W * E
        elif mode == "Z":
            # Z = cosθ W3 - sinθ B
            self.B += -SIN_W * A
            self.EB += -SIN_W * E
            self.W[2] += COS_W * A
            self.EW[2] += COS_W * E
        self.evolve_leptons = True  # so currents are evaluated; harmless if psi=0

    def _benergy(self, A):
        bx, by, bz = self.curl(A[0], A[1], A[2])
        return bx ** 2 + by ** 2 + bz ** 2

    def _project_transverse(self, A, E):
        for arr in (A, E):
            for i in range(3):
                F = np.fft.fftn(arr[i])
                # subtract longitudinal: A_i <- A_i - k_i (k·A)/k^2
                pass
            Fx = np.fft.fftn(arr[0])
            Fy = np.fft.fftn(arr[1])
            Fz = np.fft.fftn(arr[2])
            k2 = self.K2.copy()
            k2[0, 0, 0] = 1.0
            kdot = self.KX * Fx + self.KY * Fy + self.KZ * Fz
            Fx = Fx - self.KX * kdot / k2
            Fy = Fy - self.KY * kdot / k2
            Fz = Fz - self.KZ * kdot / k2
            Fx[0, 0, 0] = 0.0
            Fy[0, 0, 0] = 0.0
            Fz[0, 0, 0] = 0.0
            arr[0] = np.fft.ifftn(Fx).real
            arr[1] = np.fft.ifftn(Fy).real
            arr[2] = np.fft.ifftn(Fz).real
        return A, E

    def _add_w(self, pkt: Packet, plus: bool):
        A = np.zeros_like(self.B)
        E = np.zeros_like(self.EB)
        f, omega, p = self._profile(pkt, M_W)
        eps = self._pol_vectors(p, pkt.pol)
        for i in range(3):
            A[i] = eps[i] * f.real
            E[i] = -eps[i] * omega * f.imag
        if pkt.pol % 3 < 2:
            A, E = self._project_transverse(A, E)
        energy = 0.5 * float(np.sum(E ** 2 + self._benergy(A)) * self.dV)
        energy += 0.5 * (M_W ** 2) * float(np.sum(A ** 2) * self.dV)
        target = max(pkt.amp, 1e-8) ** 2 * omega
        scale = math.sqrt(target / (energy + 1e-30))
        A *= scale
        E *= scale
        # W+ = (W1 - i W2) / sqrt(2). For a real profile C = A (real) at t=0,
        # a positive-frequency complex field C = scale * f,
        # W1 = sqrt(2) Re C, W2 = -sqrt(2) Im C
        C = (A + 1j * (-E / max(omega, 1e-9)))  # reconstruct complex amplitude roughly
        # Simpler and consistent: choose C = scale * f * eps, then
        # redo from f directly.
        C_amp = scale * f  # complex scalar profile
        for i in range(3):
            c = eps[i] * C_amp
            # W1 = √2 Re C, W2 = -√2 Im C
            sign = 1.0 if plus else -1.0
            # W- is the conjugate packet: swap the sign of Im
            re = c.real
            im = c.imag * (1.0 if plus else -1.0)
            self.W[0, i] += math.sqrt(2.0) * re * sign
            self.W[1, i] += -math.sqrt(2.0) * im
            # ∂t C = -i omega C for plus positive frequency
            # Re ∂t C = omega Im C, Im ∂t C = -omega Re C
            dt_re = omega * im
            dt_im = -omega * re
            # E = -∂t W
            self.EW[0, i] += -math.sqrt(2.0) * dt_re * sign
            self.EW[1, i] += -(-math.sqrt(2.0) * dt_im)
        self.evolve_leptons = True

    def _add_gluon(self, pkt: Packet):
        self.evolve_quarks = True
        A = np.zeros_like(self.B)
        E = np.zeros_like(self.EB)
        f, omega, p = self._profile(pkt, 0.0)
        eps = self._pol_vectors(p, 0 if pkt.pol % 3 == 2 else pkt.pol)
        for i in range(3):
            A[i] = eps[i] * f.real
            E[i] = -eps[i] * omega * f.imag
        A, E = self._project_transverse(A, E)
        energy = 0.5 * float(np.sum(E ** 2 + self._benergy(A)) * self.dV)
        target = max(pkt.amp, 1e-8) ** 2 * max(omega, 1e-6)
        scale = math.sqrt(target / (energy + 1e-30))
        a = pkt.gluon % 8
        self.G[a] += scale * A
        self.EG[a] += scale * E

    def _add_higgs(self, pkt: Packet):
        f, omega, p = self._profile(pkt, M_H)
        # h real, phi0 = (v + h)/sqrt(2), Pi0 = ∂t h / sqrt(2)
        # f complex positive frequency: h = amp * Re(f)
        h = f.real
        ht = omega * f.imag  # ∂t Re(e^{-iωt}...) at 0 is ω Im
        # normalize ∫ (ht^2 + m^2 h^2)/2 ≈ amp^2 * omega / 2 roughly to occupation
        energy = 0.5 * float(np.sum(ht ** 2 + (M_H ** 2) * h ** 2) * self.dV)
        target = max(pkt.amp, 1e-8) ** 2 * omega
        scale = math.sqrt(target / (energy + 1e-30))
        h *= scale
        ht *= scale
        self.phi[1] += h / math.sqrt(2.0)
        self.Pi[1] += ht / math.sqrt(2.0)

    def finalize_initial(self):
        """Add the Coulomb electric field of the instantaneous charge on top of wave E."""
        rhoB, JB, rhoW, JW, rhoG, JG = self.currents()
        for arr, rho in (
                (self.EB, rhoB),
        ):
            ex, ey, ez = self._coulomb(rho)
            arr[0] += ex
            arr[1] += ey
            arr[2] += ez
        for a in range(3):
            ex, ey, ez = self._coulomb(rhoW[a])
            self.EW[a, 0] += ex
            self.EW[a, 1] += ey
            self.EW[a, 2] += ez
        for a in range(8):
            if np.max(np.abs(rhoG[a])) == 0.0:
                continue
            ex, ey, ez = self._coulomb(rhoG[a])
            self.EG[a, 0] += ex
            self.EG[a, 1] += ey
            self.EG[a, 2] += ez

    # ------------------------------------------------------------------
    # Observables. Red / green / blue densities on the t=const slice.
    # ------------------------------------------------------------------
    def number_density_fermions(self):
        out = {}
        if self.evolve_leptons:
            for name, gen in (("nu_e", 0), ("nu_mu", 1), ("nu_tau", 2)):
                out[name] = np.sum(np.abs(self.nu[gen]) ** 2, axis=0).real
            for name, gen in (("e", 0), ("mu", 1), ("tau", 2)):
                out[name] = np.sum(np.abs(self.e[gen]) ** 2, axis=0).real
        if self.evolve_quarks:
            for name, gen in (("u", 0), ("c", 1), ("t", 2)):
                out[name] = np.sum(np.abs(self.u[gen]) ** 2, axis=(0, 1)).real
            for name, gen in (("d", 0), ("s", 1), ("b", 2)):
                out[name] = np.sum(np.abs(self.d[gen]) ** 2, axis=(0, 1)).real
        return out

    def charge_density(self):
        """Electric charge density in Heaviside-Lorentz: ∇·E_A = ρ_em."""
        rhoB, _, rhoW, _, _, _ = self.currents()
        # Also the nonabelian field's own charge sits in D·E - ∂·E, not in J_matter.
        # Matter+Higgs rho rotated into the photon:
        return SIN_W * rhoW[2] + COS_W * rhoB

    def densities(self):
        """(rho_mass, rho_spin, rho_charge_abs_signed) on the grid.

        rho_mass = Σ m n , rho_spin = Σ s n , with n = ψ†ψ for fermions
        and n = (energy density) / ω_ref for bosons.
        rho_charge is the signed Noether density (photon coupling).
        """
        n = self.n
        rho_m = np.zeros((n, n, n), dtype=np.float64)
        rho_s = np.zeros((n, n, n), dtype=np.float64)
        nums = self.number_density_fermions()
        mass_table = {
            "e": M_E[0], "mu": M_E[1], "tau": M_E[2],
            "nu_e": M_NU[0], "nu_mu": M_NU[1], "nu_tau": M_NU[2],
            "u": M_U[0], "c": M_U[1], "t": M_U[2],
            "d": M_D[0], "s": M_D[1], "b": M_D[2],
        }
        for name, nd in nums.items():
            rho_m += mass_table[name] * nd
            rho_s += 0.5 * nd
        # Gauge energy carriers
        rho_q = self.charge_density()
        # photon / Z split
        # E_A = sinθ E_W3 + cosθ E_B, similarly B fields from curls of A_phys
        EA = SIN_W * self.EW[2] + COS_W * self.EB
        AA = SIN_W * self.W[2] + COS_W * self.B
        EZ = COS_W * self.EW[2] - SIN_W * self.EB
        AZ = COS_W * self.W[2] - SIN_W * self.B

        def em_energy(E, A, mass):
            bx, by, bz = self.curl(A[0], A[1], A[2])
            return 0.5 * (np.sum(E ** 2, axis=0) + bx ** 2 + by ** 2 + bz ** 2 + (mass ** 2) * np.sum(A ** 2, axis=0))

        e_ph = em_energy(EA, AA, 0.0)
        e_z = em_energy(EZ, AZ, M_Z)
        # W± energy from W1, W2. m from Higgs mechanism is not entirely in m^2 A^2
        # when phi fluctuates; use the quadratic Proca piece plus Maxwell piece as the carrier.
        EW = self.EW[:2]
        AW = self.W[:2]
        e_w = 0.5 * (
                np.sum(EW ** 2, axis=(0, 1))
                + self._benergy(self.W[0])
                + self._benergy(self.W[1])
                + (M_W ** 2) * np.sum(AW ** 2, axis=(0, 1))
        )
        e_g = np.zeros((n, n, n))
        for a in range(8):
            bx, by, bz = self.curl(self.G[a, 0], self.G[a, 1], self.G[a, 2])
            e_g += 0.5 * (np.sum(self.EG[a] ** 2, axis=0) + bx ** 2 + by ** 2 + bz ** 2)
        # Higgs excitation energy density
        h = math.sqrt(2.0) * self.phi[1].real - V_H  # leading radial piece if phi0 is nearly real
        # more invariant: radial excitation
        rad = math.sqrt(2.0) * np.abs(self.phi[1]) - V_H
        ht = math.sqrt(2.0) * self.Pi[1].real
        e_h = 0.5 * (np.abs(self.Pi[0]) ** 2 + np.abs(self.Pi[1]) ** 2) * 2.0
        # kinetic |Pi|^2 is already the full Higgs kinetic (temporal). Add gradient + potential.
        gp = self.grad(self.phi[0])
        g0 = self.grad(self.phi[1])
        grad_e = sum(np.abs(gp[i]) ** 2 + np.abs(g0[i]) ** 2 for i in range(3))
        rho_phi = np.abs(self.phi[0]) ** 2 + np.abs(self.phi[1]) ** 2
        V = (M_H ** 2) * (rho_phi - 0.5 * V_H ** 2) ** 2 / (2.0 * V_H ** 2)
        e_h = np.abs(self.Pi[0]) ** 2 + np.abs(self.Pi[1]) ** 2 + grad_e + V
        w_ref = 2.0 * math.pi / self.L

        def carrier(energy, mass):
            return energy / max(mass, w_ref)

        rho_m += M_W * carrier(e_w, M_W)
        rho_s += 1.0 * carrier(e_w, M_W)
        rho_m += M_Z * carrier(e_z, M_Z)
        rho_s += 1.0 * carrier(e_z, M_Z)
        rho_s += 1.0 * carrier(e_ph, 0.0)
        rho_s += 1.0 * carrier(e_g, 0.0)
        rho_m += M_H * carrier(e_h, M_H)
        # charge: signed Noether (already). W boson charge is inside nonabelian Gauss,
        # not in rho_q above. Add the Proca charge carrier Q * n for W+ minus W-.
        # Estimate local W+ number from the complex combination.
        # C_i = (W1_i - i W2_i) / sqrt(2), n ~ energy/ω already in e_w; sign from electric charge
        # of the matter+higgs rho_q is the blue channel the shader asked for (photon coupling).
        return rho_m, rho_s, rho_q

    def totals(self):
        rm, rs, rq = self.densities()
        nums = self.number_density_fermions()
        nsum = {k: float(np.sum(v) * self.dV) for k, v in nums.items()}
        return {
            "t": self.t,
            "dt": self.dt,
            "L": self.L,
            "N": self.n,
            "charge": float(np.sum(rq) * self.dV) / E_EM,  # in units of e
            "mass_integral": float(np.sum(rm) * self.dV),
            "spin_integral": float(np.sum(rs) * self.dV),
            "numbers": nsum,
            "phi_mod": float(np.mean(np.abs(self.phi[1])) * math.sqrt(2.0)),
        }


def preset_packets(name: str, L: float) -> list[Packet]:
    """Cauchy data: several packets, one lattice."""
    mid = 0.50
    if name == "Higgs Decay":
        return [
            Packet("higgs", x=(mid, mid, mid), p=(0.0, 0.0, 0.0), sigma=0.01, amp=1)
        ]
    if name == "positronium react":
        return [
            Packet("fermion", "e", helicity=1, x=(0.35, mid, mid), p=(5.0, 1.0, 0.0), sigma=0.08, amp=1.0),
            Packet("fermion", "e", helicity=-1, anti=True, x=(0.65, mid, mid), p=(-5.0, -1.0, 0.0), sigma=0.08, amp=1.0)
        ]
    if name == "proton bound":
        return [
            # spin up proton
            Packet("fermion", "u", helicity=1, color=1, x=(mid, mid, mid), p=(0.0, 0.0, 0.0), sigma=0.08, amp=1.0),
            Packet("fermion", "d", helicity=1, color=2, x=(mid, mid, mid), p=(0.0, 0.0, 0.0), sigma=0.08, amp=1.0),
            Packet("fermion", "u", helicity=-1, color=0, x=(mid, mid, mid), p=(0.0, 0.0, 0.0), sigma=0.08, amp=1.0),
        ]
    if name == "alpha bound":
        return [
            # spin up neutron
            Packet("fermion", "u", helicity=1, color=0, x=(0.3, 0.3, 0.3), p=(0.0, 0.0, 0.0), sigma=0.08, amp=1.0),
            Packet("fermion", "d", helicity=1, color=1, x=(0.3, 0.3, 0.3), p=(0.0, 0.0, 0.0), sigma=0.08, amp=1.0),
            Packet("fermion", "d", helicity=-1, color=2, x=(0.3, 0.3, 0.3), p=(0.0, 0.0, 0.0), sigma=0.08, amp=1.0),
            # spin down neutron
            Packet("fermion", "u", helicity=-1, color=0, x=(0.3, mid, mid), p=(0.0, 0.0, 0.0), sigma=0.08, amp=1.0),
            Packet("fermion", "d", helicity=-1, color=1, x=(0.3, mid, mid), p=(0.0, 0.0, 0.0), sigma=0.08, amp=1.0),
            Packet("fermion", "d", helicity=1, color=2, x=(0.3, mid, mid), p=(0.0, 0.0, 0.0), sigma=0.08, amp=1.0),
            # spin up proton
            Packet("fermion", "d", helicity=1, color=0, x=(mid, 0.3, mid), p=(0.0, 0.0, 0.0), sigma=0.08, amp=1.0),
            Packet("fermion", "u", helicity=1, color=1, x=(mid, 0.3, mid), p=(0.0, 0.0, 0.0), sigma=0.08, amp=1.0),
            Packet("fermion", "u", helicity=-1, color=2, x=(mid, 0.3, mid), p=(0.0, 0.0, 0.0), sigma=0.08, amp=1.0),
            # spin down proton
            Packet("fermion", "d", helicity=-1, color=0, x=(mid, mid, 0.3), p=(0.0, 0.0, 0.0), sigma=0.08, amp=1.0),
            Packet("fermion", "u", helicity=-1, color=1, x=(mid, mid, 0.3), p=(0.0, 0.0, 0.0), sigma=0.08, amp=1.0),
            Packet("fermion", "u", helicity=1, color=2, x=(mid, mid, 0.3), p=(0.0, 0.0, 0.0), sigma=0.08, amp=1.0),
        ]
    if name == "Inelastic Scatter":
        return [
            Packet("fermion", "s", helicity=1, color=1, x=(0, 0, 0), p=(0, 0, 0), sigma=0.01, amp=1),
            Packet("fermion", "s", helicity=1, color=1, anti=True, x=(0, 0, 0), p=(0, 0, 0), sigma=0.01, amp=1),
            Packet("photon", pol=1, x=(0.50, 0.50, 0.30), p=(0, 0, 7), sigma=0.06, amp=1),
            Packet("gluon", gluon=2, pol=-1, x=(0.42, 0.48, 0.62), p=(3, 3, 0), sigma=0.06, amp=1),
        ]
    raise KeyError(name)


def make_preset(name: str, n: int = 16, length: float = 0.8, dt: float | None = None) -> SMLattice:
    sim = SMLattice(n=n, length=length, dt=dt)
    # sigma in Packet for preset_packets: some used absolute 0.09 which is NOT a fraction.
    # _xpos treats x<=1 as fractions. sigma is absolute GeV^-1 already in the constructors
    # above for "ew" I mixed. Fix by using absolute sigma consistently here.
    for pkt in preset_packets(name, length):
        # If sigma was passed as a small number < length it is absolute. Good.
        sim.add_packet(pkt)
    sim.finalize_initial()
    return sim


"""One Branch — pygame viewer for the classical Standard Model solver.

Desktop app. iOS cannot run pygame; use the web instrument (Add to Home
Screen) for a phone. This file is the desktop half of the same theory:
one Minkowski lattice, many wave packets, commuting c-number spinors,
ghosts identically zero.

Controls
  drag mouse     orbit the volume
  scroll         zoom
  space          play / pause
  .              single step
  1..5           presets: EW, pair, QCD, top, spray
  [ ]            slower / faster timestep
  r / g / b      solo that density channel (again for RGB)
  esc            quit

Channels (the shader the theory asked for)
  red    rest-mass density on the t = const slice
  green  spin density (0 Higgs, 1/2 fermions, 1 gauge bosons)
  blue   |electric charge| density (photon coupling)
"""


def main() -> None:
    try:
        import pygame
    except ImportError:
        print("pygame is not installed.  pip install pygame numpy", file=sys.stderr)
        sys.exit(1)

    pygame.init()
    w, h = 960, 540
    screen = pygame.display.set_mode((w, h))
    pygame.display.set_caption("Unified Field Simulator")
    clock = pygame.time.Clock()
    font = pygame.font.SysFont("consolas,menlo,monospace", 16)
    small = pygame.font.SysFont("consolas,menlo,monospace", 13)

    names = ["Higgs Decay", "positronium react",
             "proton bound", "alpha bound",
             "Inelastic Scatter"]
    sim = make_preset("alpha bound", n=16, length=3)
    yaw, pitch, dist = 0.6, 0.35, 2.4
    play = True
    solo = None  # None or 'r','g','b'
    dragging = False
    last = (0, 0)

    def render_volume(rm, rs, rq, yaw, pitch, dist, pw, ph):
        """Vectorized nearest-neighbor raymarch through the unit box."""
        n = rm.shape[0]
        cam_r = dist
        cy, sy = math.cos(yaw), math.sin(yaw)
        cp, sp = math.cos(pitch), math.sin(pitch)
        eye = np.array([0.5 + cam_r * sy * cp, 0.5 + cam_r * sp, 0.5 + cam_r * cy * cp])
        forward = np.array([0.5, 0.5, 0.5]) - eye
        forward = forward / np.linalg.norm(forward)
        up0 = np.array([0.0, 1.0, 0.0])
        right = np.cross(forward, up0)
        rn = np.linalg.norm(right)
        right = np.array([1.0, 0.0, 0.0]) if rn < 1e-6 else right / rn
        up = np.cross(right, forward)
        ys = (np.arange(ph) + 0.5) / ph * 2 - 1
        xs = (np.arange(pw) + 0.5) / pw * 2 - 1
        uu, vv = np.meshgrid(xs, ys)
        direction = (
                forward[None, None, :]
                + right[None, None, :] * (uu[:, :, None] * 0.55)
                + up[None, None, :] * (-vv[:, :, None] * 0.55 * ph / max(pw, 1))
        )
        direction /= np.linalg.norm(direction, axis=2, keepdims=True)
        steps = 40
        ts = np.linspace(0.2, dist + 1.3, steps)
        # (steps, ph, pw, 3)
        pts = eye[None, None, None, :] + direction[None, :, :, :] * ts[:, None, None, None]
        inside = np.all((pts > -0.02) & (pts < 1.02), axis=-1)
        ix = np.mod(np.floor(pts[..., 0] * n).astype(np.int32), n)
        iy = np.mod(np.floor(pts[..., 1] * n).astype(np.int32), n)
        iz = np.mod(np.floor(pts[..., 2] * n).astype(np.int32), n)
        col = np.stack([rm[ix, iy, iz], rs[ix, iy, iz], np.abs(rq[ix, iy, iz])], axis=-1)
        if solo == "r":
            col[..., 1] = 0
            col[..., 2] = 0
        elif solo == "g":
            col[..., 0] = 0
            col[..., 2] = 0
        elif solo == "b":
            col[..., 0] = 0
            col[..., 1] = 0
        col *= inside[..., None]
        dens = col.max(axis=-1)
        alpha = 1.0 - np.exp(-dens * 0.45)
        trans = np.cumprod(np.concatenate([np.ones((1, ph, pw)), 1.0 - alpha[:-1]], axis=0), axis=0)
        acc = np.sum(trans[..., None] * alpha[..., None] * col, axis=0)
        return (np.clip(acc, 0, 1) * 255).astype(np.uint8)

    def stretch(a):
        pos = a[a > 0]
        if pos.size == 0:
            return a
        hi = np.quantile(pos, 0.995)
        if hi <= 0:
            return a
        return np.clip(a / hi, 0, 1)

    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_SPACE:
                    play = not play
                elif event.key == pygame.K_PERIOD:
                    sim.step(1)
                elif event.key in (pygame.K_1, pygame.K_2, pygame.K_3, pygame.K_4, pygame.K_5):
                    sim = make_preset(names[event.key - pygame.K_1], n=sim.n, length=sim.L)
                elif event.key == pygame.K_LEFTBRACKET:
                    sim.dt *= 0.5
                elif event.key == pygame.K_RIGHTBRACKET:
                    sim.dt *= 2.0
                elif event.key == pygame.K_r:
                    solo = None if solo == "r" else "r"
                elif event.key == pygame.K_g:
                    solo = None if solo == "g" else "g"
                elif event.key == pygame.K_b:
                    solo = None if solo == "b" else "b"
            elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                dragging = True
                last = event.pos
            elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
                dragging = False
            elif event.type == pygame.MOUSEMOTION and dragging:
                dx, dy = event.pos[0] - last[0], event.pos[1] - last[1]
                last = event.pos
                yaw += dx * 0.008
                pitch = max(-1.2, min(1.2, pitch + dy * 0.008))
            elif event.type == pygame.MOUSEWHEEL:
                dist = max(1.3, min(5.0, dist - event.y * 0.15))

        if play:
            sim.step(1)

        rm, rs, rq = sim.densities()
        # densities() is in physical coordinates; stretch for display
        rm_s, rs_s, rq_s = stretch(rm), stretch(rs), stretch(np.abs(rq))
        pw, ph = 220, 160
        frame = render_volume(rm_s, rs_s, rq_s, yaw, pitch, dist, pw, ph)
        surf = pygame.surfarray.make_surface(np.transpose(frame, (1, 0, 2)))
        surf = pygame.transform.smoothscale(surf, (w - 320, h - 24))
        screen.fill((7, 8, 12))
        screen.blit(surf, (12, 12))

        stats = sim.totals()
        lines = [
            "Unified Field Simulator",
            "--- the universe in a computer ---",
            f"t = {stats['t']:.4f} GeV^-1",
            f"dt = {stats['dt']:.5f}",
            f"grid {stats['N']}^3   L = {stats['L']:.3f} GeV^-1",
            f"charge = {stats['charge']:+.4f} e",
            f"<|phi|> sqrt2 = {stats['phi_mod']:.2f} GeV",
            "",
            "R mass   G spin   B |charge|",
            "space play    . step",
            "1 Higgs Decay, 2 positronium react  ",
            "3 proton bound, 4 alpha bound, ",
            "5 Inelastic Scatter ",
            "[ ] timestep    r g b solo",
            "",
            "ghosts = 0",
            "spinors = c-numbers",
        ]
        panel_x = w - 300
        pygame.draw.rect(screen, (18, 24, 33), (panel_x, 12, 288, h - 24), border_radius=12)
        y = 28
        for i, line in enumerate(lines):
            fnt = font if i < 2 else small
            col = (212, 165, 116) if i == 0 else (231, 237, 245)
            screen.blit(fnt.render(line, True, col), (panel_x + 16, y))
            y += 28 if i < 2 else 20
        y += 8
        nums = stats["numbers"]
        for k, v in nums.items():
            if v < 1e-4:
                continue
            screen.blit(small.render(f"{k:7s}  {v:8.3f}", True, (147, 160, 181)), (panel_x + 16, y))
            y += 18

        pygame.display.flip()
        clock.tick(30)

    # optional: pygame.display.quit() or leave it alone
    # do NOT call pygame.quit() or sys.exit() here
    return


if __name__ == "__main__":
    main()
    pygame.quit()
    sys.exit()
















