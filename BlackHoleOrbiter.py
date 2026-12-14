import numpy as np
from scipy.linalg import expm
import pygame
import math
import sys
"""
Black Hole Orbiter

Author: Erik Jorgensen
Date: 2009-08-22

Improvements over Numerical Relativity:
  1. Translated from a PDE grid solver into a Python ODE trajectory solver,
    which opens the possibility of making a scientifically accurate game-engine
    with pygame visualizations while keeping low level control
    throughout for critical features.
  2. Simulates General Relativity Numerically, by referencing a 1975 paper
    "A Lorentz Covariant Treatment of the Kerr-Schild Geometry" by Gurses and Gursey.
    It is the only known way to fully simulate the General Theory of Relativity
    by using the only coordinate system that exactly linearizes the
    Einstein Field Equations, and does so without Supercomputing Clusters.
  3. Keeps my complete unifying vision of a Unified Field Theory intact.
    To do this requires a paradigm shift where every particle
    is also a rotating black hole, a field quantum, and an observer.
    This means one recovers Lorentz Covariant Motion in Special Relativity,
    Newtonian Force Laws of Universal Gravitation, Quantum Mechanics, and
    Multi-Particle Theory, with both mass and spin as particle invariants.

"""
Relativity = True
Gravity = True
Quantum = True
def metric() -> np.ndarray:
    return np.diag([-1.0, 1.0, 1.0, 1.0])
def lorentz_transform_matrix(Kx: float, Ky: float, Kz: float,
                             Jx: float, Jy: float, Jz: float) -> np.ndarray:
    M = np.array([[0.0,  Kx,   Ky,   Kz],
                  [Kx,  0.0,  -Jz,   Jy],
                  [Ky,   Jz,  0.0,  -Jx],
                  [Kz,  -Jy,   Jx,  0.0]])
    return expm(M)
def boost_matrix_from_3vel(v3) -> np.ndarray:
    vx, vy, vz = float(v3[0]), float(v3[1]), float(v3[2])
    vmag = math.sqrt(vx*vx + vy*vy + vz*vz)
    if vmag < 1e-14:
        return np.eye(4)
    vmag_c = min(vmag, 1.0 - 1e-10)
    rapidity = math.atanh(vmag_c)
    nx, ny, nz = vx/vmag, vy/vmag, vz/vmag
    return lorentz_transform_matrix(nx*rapidity, ny*rapidity, nz*rapidity,
                                    0.0, 0.0, 0.0)
def lorentz_inverse(Lambda: np.ndarray) -> np.ndarray:
    eta = metric()
    return eta @ Lambda.T @ eta
def rotation_to_align_spin(spin_unit) -> tuple:
    nx, ny, nz = float(spin_unit[0]), float(spin_unit[1]), float(spin_unit[2])
    cos_theta = max(-1.0, min(1.0, nz))
    if cos_theta > 1.0 - 1e-12:
        return np.eye(4), np.eye(4)
    if cos_theta < -1.0 + 1e-12:
        R     = lorentz_transform_matrix(0, 0, 0, math.pi, 0, 0)
        R_inv = lorentz_transform_matrix(0, 0, 0, -math.pi, 0, 0)
        return R, R_inv
    theta     = math.acos(cos_theta)
    sin_theta = math.sqrt(max(1.0 - cos_theta*cos_theta, 0.0))
    omx =  theta * ny / sin_theta
    omy = -theta * nx / sin_theta
    omz = 0.0
    R     = lorentz_transform_matrix(0, 0, 0,  omx,  omy, omz)
    R_inv = lorentz_transform_matrix(0, 0, 0, -omx, -omy, omz)
    return R, R_inv
def interval(v: np.ndarray) -> float:
    return -v[0 ] *v[0] + v[1 ] *v[1] + v[2 ] *v[2] + v[3 ] *v[3]
def normalize_4velocity(u: np.ndarray) -> np.ndarray:
    n2 = interval(u)
    if abs(n2) < 1e-14:
        return u
    return u / math.sqrt(max(-n2, 1e-14))
def normalize_4spin(j: np.ndarray) -> np.ndarray:
    n2 = interval(j)
    if abs(n2) < 1e-14:
        return j
    return j / math.sqrt(max(n2, 1e-14))
def four_velocity_from_3velocity(v3) -> np.ndarray:
    vx, vy, vz = float(v3[0]), float(v3[1]), float(v3[2])
    vmag = math.sqrt(vx*vx + vy*vy + vz*vz)
    vmag = min(vmag, 1.0 - 1e-10)
    gamma = 1.0 / math.sqrt(1.0 - vmag*vmag)
    return np.array([gamma, gamma*vx, gamma*vy, gamma*vz])
def three_velocity_from_4velocity(u: np.ndarray) -> np.ndarray:
    if abs(u[0]) < 1e-14:
        return np.zeros(3)
    return u[1:4] / u[0]
def _ks_r(a: float, x: float, y: float, z: float) -> float:
    R2 = x* x + y * y + z * z
    Ra = R2 - a * a
    b3 = math.sqrt(Ra * Ra + 4.0 * a * a * z * z)
    r2 = (Ra + b3) * 0.5
    return math.sqrt(max(r2, 0.0))
def _ks_H(m: float, a: float, r: float, z: float) -> float:
    denom = r ** 4 + a * a * z * z
    if denom < 1e-30:
        return 0.0
    return 2.0 * m * r ** 3 / denom
def _ks_L(a: float, r: float, x: float, y: float, z: float) -> np.ndarray:
    L = np.zeros(4)
    denom = r * r + a * a
    L[0] = 1
    if denom > 1e-30:
        L[1] = (r * x + a * y) / denom
        L[2] = (r * y - a * x) / denom
    if r > 1e-30:
        L[3] = z / r
    return L
def kerr_tetrad_restframe(m: float, a: float, x3) -> np.ndarray:
    x, y, z = float(x3[0]), float(x3[1]), float(x3[2])
    eta = metric()
    r = _ks_r(a, x, y, z)
    H = _ks_H(m, a, r, z)
    L = _ks_L(a, r, x, y, z)
    l = eta @ L
    e = np.eye(4) + 0.5 * H * np.outer(L, l)
    return e
def kerr_metric_restframe(m: float, a0: float, x3) -> np.ndarray:
    eta = metric()
    e = kerr_tetrad_restframe(m, a0, x3)
    return (np.einsum('ab,ua,vb->uv', eta, e, e))
def christoffel_fd(x3, m: float, a: float, eps: float = 1e-6) -> np.ndarray:
    dg = np.zeros((4, 4, 4))
    for i in range(3):
        dx = np.zeros(3)
        dx[i] = eps
        gp = kerr_metric_restframe(m, a, np.asarray(x3, float) + dx)
        gm = kerr_metric_restframe(m, a, np.asarray(x3, float) - dx)
        dg[i + 1] = (gp - gm) / (2.0 * eps)
    ginv = np.linalg.inv(kerr_metric_restframe(m, a, x3))
    return 0.5 * (np.einsum('mn,anb->mab', ginv, dg)
                  + np.einsum('mn,bna->mab', ginv, dg)
                  - np.einsum('mn,nab->mab', ginv, dg))
def geodesic_acceleration(u: np.ndarray, Gamma: np.ndarray) -> np.ndarray:
    return -np.einsum('mab,a,b->m', Gamma, u, u)
def geodesic_spin_transport(j: np.ndarray, u: np.ndarray, Gamma: np.ndarray) -> np.ndarray:
    return -np.einsum('mab,a,b->m', Gamma, j, u)
def Initialize_spin_vector(j: np.ndarray, u: np.ndarray):
    j[0] = (j[1] * u[1] + j[2] * u[2] + j[3] * u[3]) / u[0]
    return j
class Particle:
    def __init__(self, pos4: np.ndarray, vel4: np.ndarray, spin4: np.ndarray,
                 mass: float,
                 name: str = ""):
        self.pos = pos4.astype(float).copy()
        self.vel = normalize_4velocity(vel4.astype(float).copy())
        self.spin = Initialize_spin_vector(spin4.astype(float).copy(), self.vel)
        self.mass = mass
        self.name = name
        self.proper_time: float = 0.0
        self._cache: list = [self._snapshot()]
        self.parent_ids = []
        self.children = []
        self.birth_time = None
        self.death_time = None
        self.is_ghost = False
    def _snapshot(self) -> dict:
        return {
            't': float(self.pos[0]),
            'pos': self.pos.copy(),
            'vel': self.vel.copy(),
            'spin': self.spin.copy(),
            'lam': self.proper_time,
        }
    def record(self) -> None:
        self._cache.append(self._snapshot())
    @property
    def coord_time(self) -> float:
        return float(self.pos[0])
    @property
    def cache_t_min(self) -> float:
        return self._cache[0]['t']
    @property
    def cache_t_max(self) -> float:
        return self._cache[-1]['t']
    def interpolate_at(self, t_query: float):
        cache = self._cache
        if t_query <= cache[0]['t']:
            return cache[0]['pos'].copy(), cache[0]['vel'].copy(), cache[0]['spin'].copy(), cache[0]['lam']
        if t_query >= cache[-1]['t']:
            return cache[-1]['pos'].copy(), cache[-1]['vel'].copy(), cache[-1]['spin'].copy(), cache[-1]['lam']
        lo, hi = 0, len(cache) - 1
        while hi - lo > 1:
            mid = (lo + hi) >> 1
            if cache[mid]['t'] <= t_query:
                lo = mid
            else:
                hi = mid
        a0, a1 = cache[lo], cache[hi]
        dt = a1['t'] - a0['t']
        if dt < 1e-15:
            return a0['pos'].copy(), a0['vel'].copy(), a0['spin'].copy(), a0['lam']
        frac = (t_query - a0['t']) / dt
        pos = a0['pos'] + frac * (a1['pos'] - a0['pos'])
        vel = a0['vel'] + frac * (a1['vel'] - a0['vel'])
        spin = a0['spin'] + frac * (a1['spin'] - a0['spin'])
        lam = a0['lam'] + frac * (a1['lam'] - a0['lam'])
        return pos, vel, spin, lam
    def retarded_position(self, observer_pos4: np.ndarray,
                          tol: float = 1e-10, max_iter: int = 64):
        t_obs = float(observer_pos4[0])
        x_obs = observer_pos4[1:4]
        t_lo = self.cache_t_min
        t_hi = min(self.cache_t_max, t_obs)
        if t_hi <= t_lo:
            return self._cache[0]['pos'].copy(), self._cache[0]['vel'].copy(), self._cache[0]['spin'].copy(), \
            self._cache[0]['lam']
        def residual(t_ret: float) -> float:
            pos_r, vel_r, spin_r, lam_r = self.interpolate_at(t_ret)
            dx = pos_r[1:4] - x_obs
            dist = math.sqrt(float(np.dot(dx, dx)))
            return (t_obs - t_ret) - dist
        f_lo = residual(t_lo)
        f_hi = residual(t_hi)
        if f_lo * f_hi > 0:
            t_ret = t_lo if abs(f_lo) < abs(f_hi) else t_hi
        else:
            for _ in range(max_iter):
                t_mid = 0.5 * (t_lo + t_hi)
                f_mid = residual(t_mid)
                if abs(f_mid) < tol:
                    break
                if f_lo * f_mid <= 0.0:
                    t_hi = t_mid
                    f_hi = f_mid
                else:
                    t_lo = t_mid
                    f_lo = f_mid
            t_ret = 0.5 * (t_lo + t_hi)
        return self.interpolate_at(t_ret)
def QuantumRestWave(pos4: np.ndarray, M:float) -> complex:
    B2 = (M * pos4[0])
    A2 = 0
    B1 = - (M ** 5 * pos4[0] / 2)
    A1 = (-M ** 3 * np.sqrt(pos4[1] ** 2 + pos4[2] ** 2 + pos4[3] ** 2))
    if Relativity and Gravity:
        B = B1 + B2
        A = A1 + A2
    elif Relativity and not Gravity:
        B = B2
        A = A2
    elif Gravity and not Relativity:
        B = B1
        A = A1
    elif not Gravity and not Relativity:
        B = 0
        A = 0
    return np.exp(A+B*1j)
def acceleration_and_quantum_wave(particle: Particle,
                         sources: list, pos4_eps: np.ndarray) -> tuple:
    du_total = np.zeros(4)
    dj_total = np.zeros(4)
    Psi = 0 + 0j
    for src in sources:
        x_ret, u_ret, j_ret, lam_ret = src.retarded_position(particle.pos)
        v3_src = three_velocity_from_4velocity(u_ret)
        Lambda_to_src = boost_matrix_from_3vel(-v3_src)
        Lambda_from_src = lorentz_inverse(Lambda_to_src)
        u_part = Lambda_to_src @ particle.vel
        j_part = Lambda_to_src @ particle.spin
        dx_src = Lambda_to_src @ (particle.pos - x_ret)
        j_src = Lambda_to_src @ j_ret
        norm_j_src = normalize_4spin(j_src)
        spin_a = math.sqrt(max(interval(j_src), 1e-14))
        if spin_a > 1e-14:
            spin_unit = (norm_j_src[1], norm_j_src[2], norm_j_src[3])
        else:
            spin_unit = np.array([0.0, 0.0, 1.0])
        R_to_z, R_from_z = rotation_to_align_spin(spin_unit)
        Q_dx_src = Lambda_to_src @ ((particle.pos + pos4_eps) - x_ret)
        dx_rot = R_to_z @ dx_src
        u_rot = R_to_z @ u_part
        j_rot = R_to_z @ j_part
        Q_dx_rot = R_to_z @ Q_dx_src
        Psi += QuantumRestWave(Q_dx_rot, src.mass)
        x_rel = dx_rot[1:4]
        u_rot0 = - metric() @ u_rot
        j_rot0 = metric() @ j_rot
        Gamma = christoffel_fd(x_rel, src.mass, spin_a)
        du_rot = geodesic_acceleration(u_rot0, Gamma)
        dj_rot = geodesic_spin_transport(j_rot0, u_rot0, Gamma)
        du_src_frame = R_from_z @ du_rot
        dj_src_frame = R_from_z @ dj_rot
        du_total += Lambda_from_src @ du_src_frame
        dj_total += Lambda_from_src @ dj_src_frame
    return du_total, dj_total, Psi
def QuantumPath(particle, sources, M:float) -> np.ndarray:
    _, _, Psi0 = acceleration_and_quantum_wave(particle, sources, np.array([0, 0, 0, 0]))
    _, _, PsiT = acceleration_and_quantum_wave(particle, sources, np.array([1, 0, 0, 0]))
    _, _, PsiX = acceleration_and_quantum_wave(particle, sources, np.array([0, 1, 0, 0]))
    _, _, PsiY = acceleration_and_quantum_wave(particle, sources, np.array([0, 0, 1, 0]))
    _, _, PsiZ = acceleration_and_quantum_wave(particle, sources, np.array([0, 0, 0, 1]))
    Dpsi = np.array([0,0,0,0], dtype = complex)
    Dpsi[0] = PsiT-Psi0
    Dpsi[1] = PsiX-Psi0
    Dpsi[2] = PsiY-Psi0
    Dpsi[3] = PsiZ-Psi0
    phase_complex = - metric() @ Dpsi / (M*(Psi0+1))
    u = np.real(phase_complex)
    v = np.imag(phase_complex)
    return v+u
def QuantumNoise(particle: Particle, dlambda: float) -> np.ndarray:
    M = particle.mass
    v4 = particle.vel
    dr = np.sqrt(dlambda / M)
    deltaX = np.zeros((4))
    deltaX[0] = 0
    deltaX[1] = np.random.normal() * dr
    deltaX[2] = np.random.normal() * dr
    deltaX[3] = np.random.normal() * dr
    v3 = three_velocity_from_4velocity(v4)
    if Relativity:
        Lambda_from_rest = boost_matrix_from_3vel(v3)
    else:
        Lambda_from_rest = np.eye(4)
    dX4 = Lambda_from_rest @ deltaX
    return dX4
def flatten_quantum_velocity(vel4: np.ndarray, Q_vel4: np.ndarray, dlambda) -> np.ndarray:
    v3 = three_velocity_from_4velocity(vel4)
    if Relativity:
        Lambda_to_rest = boost_matrix_from_3vel(-v3)
    else:
        Lambda_to_rest = np.eye(4)
    Q_rest = Lambda_to_rest @ Q_vel4
    rest = Lambda_to_rest @ vel4
    Q_rest[0] = 0
    dx4 = lorentz_inverse(Lambda_to_rest) @ (Q_rest + rest) * dlambda
    return dx4
def euler_step(particle: Particle, dlambda: float,
               sources: list) -> None:
    if Gravity:
        du, dj, _ = acceleration_and_quantum_wave(particle, sources, np.zeros(4))
        particle.vel = particle.vel + du * dlambda
        particle.spin = particle.spin + dj * dlambda
    if Quantum:
        Q_vel = QuantumPath(particle, sources, particle.mass)
        dx4 = flatten_quantum_velocity(particle.vel, Q_vel, dlambda)
        dX4 = dx4 + QuantumNoise(particle, dlambda)
        particle.pos += dX4
    else:
        particle.pos += particle.vel * dlambda
    particle.proper_time += dlambda
    particle.record()
def advance_to_coord_time(particle: Particle, t_target: float,
                          dlambda: float, sources: list,
                          integrator=euler_step) -> None:
    while (particle.coord_time < t_target):
        integrator(particle, dlambda, sources)
def build_observer_view(observer: Particle,
                        particles: list,
                        ghosts: list = None):
    if ghosts is None:
        ghosts = []
    x_obs = observer.pos.copy()
    u_obs = observer.vel.copy()
    if Relativity:
        v3_obs = three_velocity_from_4velocity(u_obs)
        Lambda_to_obs = boost_matrix_from_3vel(-v3_obs)
        candidates = list(particles) + list(ghosts)
    else:
        Lambda_to_obs = np.eye(4)
        candidates = list(particles)
    events = []
    for src in candidates:
        if src is observer:
            continue
        if Relativity:
            x_ret, u_ret, j_ret, lam_ret = src.retarded_position(x_obs)
            t_ret = float(x_ret[0])
            if src.birth_time is not None:
                if t_ret < src.birth_time + 1e-8:
                    continue
                if abs(t_ret - src.cache_t_min) < 1e-8:
                    continue
            if src.death_time is not None:
                if t_ret >= src.death_time - 1e-6:
                    continue
                if t_ret >= src.cache_t_max - 1e-6:
                    continue
        else:
            x_ret = src.pos
            u_ret = src.vel
            j_ret = src.spin
            lam_ret = x_obs[0]
            t_ret = float(lam_ret)
        dx_lab = x_ret - x_obs
        dx_obs = Lambda_to_obs @ dx_lab
        U_obs = Lambda_to_obs @ u_ret
        J_obs = Lambda_to_obs @ j_ret
        events.append({
            'name': src.name,
            'x4_obs': dx_obs,
            'v4_obs': U_obs,
            'j4_obs': J_obs,
            'lambda_src_ret': lam_ret,
            'src_mass': src.mass,
            'is_ghost': src.is_ghost,
            'death_time': src.death_time,
            't_ret': t_ret,
        })
    return events
def newtonian_gravity(particle: Particle,
                         sources: list) -> np.ndarray:
    du_total = np.zeros(4)
    for src in sources:
        dx_src = (particle.pos - src.pos)[1:4]
        r = np.linalg.norm(dx_src)
        du = np.zeros(4)
        du[1:4] = - src.mass * dx_src / r**3
        du_total += du
    return du_total
def newton_step(particle: Particle,
               sources: list, dlambda: float) -> None:
    if Gravity:
        du = newtonian_gravity(particle, sources)
        particle.vel = particle.vel + du * dlambda
    particle.vel[0] = 1
    if Quantum:
        Q_vel = QuantumPath(particle, sources, particle.mass)
        dx4 = flatten_quantum_velocity(particle.vel, Q_vel, dlambda)
        dX4 = dx4 + QuantumNoise(particle, dlambda)
        particle.pos += dX4
    else:
        particle.pos = particle.pos + particle.vel * dlambda
    particle.proper_time += dlambda
    particle.pos[0] = particle.proper_time
def rebase_newtonian_observer(particles: list, observer_name: str):
    particles_by_name = {p.name: p for p in particles}
    observer = particles_by_name[observer_name]
    v3_obs = observer.vel[1:4]
    x3_obs = observer.pos[1:4]
    for p in particles:
        p.vel[1:4] -= v3_obs
        p.pos[1:4] -= x3_obs
        p.vel[0] = 1
        p.pos[0] = observer.pos[0]
    observer.vel = np.array([1,0,0,0])
    observer.pos[1:4] = np.array([0,0,0])
    return particles
def run_nbody_step(particles: list,
                   ghosts: list,
                   observer_name: str,
                   dlambda: float):
    particles_by_name = {p.name: p for p in particles}
    observer = particles_by_name[observer_name]
    other_particles = [p for p in particles if p is not observer]
    if Relativity:
        euler_step(observer, dlambda, other_particles)
        t_target = observer.coord_time
        for p in other_particles:
            p_sources = [q for q in particles if q is not p]
            advance_to_coord_time(p, t_target, dlambda, p_sources)
    else:
        for p in particles:
            p_sources = [q for q in particles if q is not p]
            newton_step(p , p_sources , dlambda)
    view_events = build_observer_view(observer, particles, ghosts)
    t_target = observer.coord_time
    return view_events, t_target, particles, ghosts
def rebind_observer(observer, particles):
    if observer in particles:
        return observer
    for p in particles:
        if observer.name in p.parent_ids:
            return p
    return min(
        particles,
        key=lambda p: np.linalg.norm(p.pos - observer.pos)
    )
def relative_ks_r(p_obs: Particle, p_src: Particle) -> float:
    x_ret0, u_ret0, j_ret0, lam_ret0 = p_src.retarded_position(p_obs.pos.copy())
    v3_src = three_velocity_from_4velocity(u_ret0)
    Lambda_to_src = boost_matrix_from_3vel(-v3_src)
    dx_src = Lambda_to_src @ (p_obs.pos - x_ret0)
    j_src = Lambda_to_src @ j_ret0
    spin_a = math.sqrt(max(interval(j_src), 1e-14))
    if spin_a > 1e-14:
        norm_j = normalize_4spin(j_src)
        spin_unit = (norm_j[1], norm_j[2], norm_j[3])
    else:
        spin_unit = np.array([0.0, 0.0, 1.0])
    R_to_z, _ = rotation_to_align_spin(spin_unit)
    dx_rot = R_to_z @ dx_src
    x_rel = dx_rot[1:4]
    return _ks_r(spin_a, x_rel[0], x_rel[1], x_rel[2])
def is_singularity(p1: Particle, p2: Particle, eps: float = 1) -> bool:
    r12 = relative_ks_r(p1, p2)
    r21 = relative_ks_r(p2, p1)
    return min(r12, r21) < eps
def renorm_via_tetrad(V_lab: np.ndarray,
                      src: Particle,
                      obs_pos: np.ndarray) -> np.ndarray:
    v3_src = three_velocity_from_4velocity(src.vel)
    Lambda_to_src = boost_matrix_from_3vel(-v3_src)
    Lambda_from_src = lorentz_inverse(Lambda_to_src)
    V_src = Lambda_to_src @ V_lab
    dx_src = Lambda_to_src @ (obs_pos - src.pos)
    j_src = Lambda_to_src @ src.spin
    spin_a = math.sqrt(max(interval(j_src), 1e-14))
    if spin_a > 1e-14:
        norm_j = normalize_4spin(j_src)
        spin_unit = (norm_j[1], norm_j[2], norm_j[3])
    else:
        spin_unit = np.array([0.0, 0.0, 1.0])
    R_to_z, R_from_z = rotation_to_align_spin(spin_unit)
    V_rot = R_to_z @ V_src
    dx_rot = R_to_z @ dx_src
    x_rel = dx_rot[1:4]
    e = kerr_tetrad_restframe(src.mass, spin_a, x_rel).copy()
    e_map = e.T
    V_local = e_map @ V_rot
    V_src_frame = R_from_z @ V_local
    V_lab_ren = Lambda_from_src @ V_src_frame
    return V_lab_ren
def merge_particles_tetrad(p1: Particle, p2: Particle) -> Particle:
    P1 = p1.mass * p1.vel
    P2 = p2.mass * p2.vel
    J1 = p1.spin.copy() * p1.mass
    J2 = p2.spin.copy() * p2.mass
    P1_ren = renorm_via_tetrad(P1, p2, p1.pos)
    J1_ren = renorm_via_tetrad(J1, p2, p1.pos)
    P2_ren = renorm_via_tetrad(P2, p1, p2.pos)
    J2_ren = renorm_via_tetrad(J2, p1, p2.pos)
    P_new = P1_ren + P2_ren
    m_new = math.sqrt(max(-(interval(P_new)), 1e-14))
    u_new = P_new / m_new
    X3 = (p1.pos - p2.pos)
    P3 = (p1.vel * p1.mass - p2.vel * p2.mass)
    v3_new = three_velocity_from_4velocity(u_new)
    Lambda_to_rest = boost_matrix_from_3vel(-v3_new)
    X0 = Lambda_to_rest @ X3
    P0 = Lambda_to_rest @ P3
    J3_rest = np.array([0,
                        P0[2] * X0[3] - X0[2] * P0[3],
                        P0[3] * X0[1] - X0[3] * P0[1],
                        P0[1] * X0[2] - X0[1] * P0[2]])
    Lambda_from_rest = lorentz_inverse(Lambda_to_rest)
    J3 = Lambda_from_rest @ J3_rest
    J_new = (J1_ren + J2_ren + J3) / m_new
    x_new = (p1.mass * p1.pos + p2.mass * p2.pos) / (p1.mass + p2.mass)
    merged = Particle(
        pos4=x_new,
        vel4=u_new,
        spin4=J_new,
        mass=m_new,
        name=f"{p1.name}+{p2.name}"
    )
    merged.parent_ids = [p1.name, p2.name]
    p1.children.append(merged)
    p2.children.append(merged)
    return merged
def horizon_radius(p: Particle) -> float:
    M = p.mass
    return 2 * M
def check_merger_condition(p1: Particle, p2: Particle) -> bool:
    x1 = p1.pos[1:4]
    x2 = p2.pos[1:4]
    r12 = float(np.linalg.norm(x1 - x2))
    R1 = horizon_radius(p1)
    R2 = horizon_radius(p2)
    return r12 <= (R1 + R2)
def apply_mergers(particles, ghosts, dlambda_plunge=1, max_plunge_steps=2000):
    new_live = []
    new_ghosts = list(ghosts)
    skip = set()
    for i, p1 in enumerate(particles):
        if i in skip:
            continue
        for j, p2 in enumerate(particles):
            if j <= i or j in skip:
                continue
            if not check_merger_condition(p1, p2):
                continue
            singularity_hit = False
            for _ in range(max_plunge_steps):
                if is_singularity(p1, p2):
                    singularity_hit = True
                    break
                try:
                    len1 = len(p1._cache)
                    len2 = len(p2._cache)
                    euler_step(p1, dlambda_plunge, [p2])
                    euler_step(p2, dlambda_plunge, [p1])
                    if (np.linalg.norm(p1.pos[1:4] - p2.pos[1:4]) > (p1.mass + p2.mass) or
                            abs(p1.vel[0]) > 100 or abs(p2.vel[0]) > 100 or
                            not np.all(np.isfinite(p1.pos)) or not np.all(np.isfinite(p2.pos))):
                        p1._cache = p1._cache[:len1]
                        p2._cache = p2._cache[:len2]
                        if len1 > 0:
                            last = p1._cache[-1]
                            p1.pos, p1.vel, p1.spin = last['pos'], last['vel'], last['spin']
                            p1.proper_time = last['lam']
                        if len2 > 0:
                            last = p2._cache[-1]
                            p2.pos, p2.vel, p2.spin = last['pos'], last['vel'], last['spin']
                            p2.proper_time = last['lam']
                        singularity_hit = True
                        break
                except Exception:
                    p1._cache = p1._cache[:len1]
                    p2._cache = p2._cache[:len2]
                    singularity_hit = True
                    break
            if not singularity_hit:
                singularity_hit = True
            t_merge = max(p1.coord_time, p2.coord_time)
            merged = merge_particles_tetrad(p1, p2)
            merged.birth_time = t_merge
            p1.death_time = t_merge
            p2.death_time = t_merge
            p1.is_ghost = True
            p2.is_ghost = True
            new_ghosts.append(p1)
            new_ghosts.append(p2)
            new_live.append(merged)
            skip.add(i)
            skip.add(j)
            break
        else:
            if not p1.is_ghost:
                new_live.append(p1)
    return new_live, new_ghosts
def prune_ghosts(ghosts, observer):
    alive_ghosts = []
    x_obs = observer.pos
    for g in ghosts:
        if g.death_time is None:
            alive_ghosts.append(g)
            continue
        if g.cache_t_max < g.death_time - 1e-6:
            alive_ghosts.append(g)
            continue
        x_ret, _, _, _ = g.retarded_position(x_obs)
        t_ret = float(x_ret[0])
        if t_ret < g.death_time - 1e-6 and t_ret < g.cache_t_max - 1e-6:
            alive_ghosts.append(g)
    return alive_ghosts
def _composite_transform(observer: Particle):
    u_obs = observer.vel.copy()
    v3_obs = three_velocity_from_4velocity(u_obs)
    Lambda_to_obs = boost_matrix_from_3vel(-v3_obs)
    return Lambda_to_obs
def _transform_entry(entry: dict, L: np.ndarray, x_obs: np.ndarray) -> dict:
    pos_rel = entry["pos"] - x_obs
    pos_new = L @ pos_rel
    vel_new = L @ entry["vel"]
    spin_new = L @ entry["spin"]
    return {
        "t": float(pos_new[0]),
        "pos": pos_new.copy(),
        "vel": vel_new.copy(),
        "spin": spin_new.copy(),
        "lam": entry["lam"],
    }
def rebase_caches(particles, ghosts, observer_name, reinit_observer_spin=True):
    particles_by_name = {p.name: p for p in particles}
    if observer_name not in particles_by_name:
        raise ValueError(f"Observer '{observer_name}' not found in particles")
    observer = particles_by_name[observer_name]
    x_obs = observer.pos.copy()
    L = _composite_transform(observer)
    all_bodies = list(particles) + list(ghosts)
    for body in all_bodies:
        if not body._cache:
            continue
        new_cache = [_transform_entry(e, L, x_obs) for e in body._cache]
        new_cache.sort(key=lambda e: e["t"])
        body._cache = new_cache
        last = new_cache[-1]
        body.pos = last["pos"].copy()
        body.vel = last["vel"].copy()
        body.spin = last["spin"].copy()
        body.proper_time = last["lam"]
        if body.birth_time is not None:
            body.birth_time = new_cache[0]["t"]
        if body.death_time is not None:
            body.death_time = new_cache[-1]["t"]
    observer.pos = np.array([0.0, 0.0, 0.0, 0.0])
    observer.vel = np.array([1.0, 0.0, 0.0, 0.0])
    if reinit_observer_spin:
        observer.spin = Initialize_spin_vector(observer.spin.copy(), observer.vel)
    observer.proper_time = 0.0
    observer.birth_time = 0.0
    if observer._cache:
        observer._cache[-1] = {
            "t": 0.0,
            "pos": observer.pos.copy(),
            "vel": observer.vel.copy(),
            "spin": observer.spin.copy(),
            "lam": observer.proper_time,
        }
    return particles, ghosts
class SceneMenu:
    def __init__(self):
        self.active = False
        self.text = ""
        self.message = "Type a scene number, then press Enter."
        self.font = pygame.font.Font(None, 30)
        self.small_font = pygame.font.Font(None, 23)
    def open(self):
        self.active = True
        self.text = ""
        self.message = "Type a scene number, then press Enter."
    def close(self):
        self.active = False
    def handle_event(self, event):
        if event.type != pygame.KEYDOWN:
            return None
        if event.key == pygame.K_ESCAPE:
            self.close()
            return None
        if event.key == pygame.K_BACKSPACE:
            self.text = self.text[:-1]
            return None
        if event.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
            if not self.text:
                self.message = "Enter a scene number first."
                return None
            return int(self.text)
        if event.unicode in "0123456789":
            self.text += event.unicode
            self.message = "Type a scene number, then press Enter."
        return None
    def draw(self, screen):
        width, height = screen.get_size()
        overlay = pygame.Surface((width, height), pygame.SRCALPHA)
        overlay.fill((0, 0, 0, 170))
        screen.blit(overlay, (0, 0))
        panel = pygame.Rect(0, 0, 440, 180)
        panel.center = (width // 2, height // 2)
        pygame.draw.rect(screen, (28, 32, 42), panel, border_radius=12)
        pygame.draw.rect(screen, (120, 180, 255), panel, width=2, border_radius=12)
        title = self.font.render("Load scene", True, (245, 247, 255))
        prompt = self.small_font.render(
            f"Scene number: {self.text}_", True, (225, 230, 240)
        )
        message = self.small_font.render(
            self.message, True, (165, 205, 255)
        )
        help_text = self.small_font.render(
            "Enter: load    Esc: cancel    Backspace: erase",
            True,
            (175, 180, 195),
        )
        screen.blit(title, (panel.x + 24, panel.y + 20))
        screen.blit(prompt, (panel.x + 24, panel.y + 65))
        screen.blit(message, (panel.x + 24, panel.y + 102))
        screen.blit(help_text, (panel.x + 24, panel.y + 138))
def spawn_grid(n, spacing):
    pts = []
    counter = 0
    for i in range(n):
        x = np.random.normal() * spacing
        y = np.random.normal() * spacing
        z = np.random.normal() * spacing
        pos4 = np.array([0.0, x, y, z])
        vel4 = four_velocity_from_3velocity((0, 0, 0))
        spin = np.array([
            0.0,
            np.random.normal(),
            np.random.normal(),
            np.random.normal()
        ])
        pts.append(
            Particle(
                pos4=pos4,
                vel4=vel4,
                spin4=spin,
                mass=np.random.uniform(),
                name=f"p{counter}"
            )
        )
        counter += 1
    return pts
def run_example_debug(n, r):
    particles = []
    particles += spawn_grid(n, r)
    observer = particles[0]
    observer_name = observer.name
    dlambda = 1
    return particles, observer_name, dlambda
def run_example():
    M = 10
    r0 = 100
    v_c = math.sqrt(M / r0)
    t_ret0 = np.sqrt(r0 ** 2 + (r0 * 15) ** 2)
    p1 = Particle(
        pos4=np.array([-t_ret0, 0.0, -r0, r0 * 15]),
        vel4=four_velocity_from_3velocity((v_c/2, 0.0, 0.0)),
        mass=M,
        spin4=np.array([0.0, 0.4, 0.3, 1.2]),
        name="p1",
    )
    p1.birth_time = p1.pos[0]
    p2 = Particle(
        pos4=np.array([-t_ret0, 0.0, r0, r0 * 15]),
        vel4=four_velocity_from_3velocity((-v_c/2 , 0.0, 0.0)),
        mass=M,
        spin4=np.array([0.0, -0.0, 0.0, 0.0]),
        name="p2",
    )
    p2.birth_time = p2.pos[0]
    p3 = Particle(
        pos4=np.array([0.0, 0, 0, 0]),
        vel4=four_velocity_from_3velocity((0.0, 0.0, -0.0)),
        mass=M,
        spin4=np.array([0.0, 0.0, 0.0, 0.0]),
        name="p3",
    )
    p3.birth_time = p3.pos[0]
    particles = [p1, p2, p3]
    observer_name = "p3"
    dlambda = 10
    return particles, observer_name, dlambda
def run_cube_demo():
    M = 0.1
    r = 10**13
    vel4 = four_velocity_from_3velocity((0, 0, 0))
    spin = np.array([
        0.0,
        0.0,
        0.0,
        0.0
    ])
    p0 = Particle(
        pos4=np.array([0, r / 2, r / 2, r / 2]),
        vel4=vel4,
        spin4=spin,
        mass=M,
        name="p0"
    )
    p0.birth_time = p0.pos[0]
    p1 = Particle(
        pos4=np.array([0, - r / 2, r / 2, r / 2]),
        vel4=vel4,
        spin4=spin,
        mass=M,
        name="p1"
    )
    p1.birth_time = p1.pos[0]
    p2 = Particle(
        pos4=np.array([0, r / 2, - r / 2, r / 2]),
        vel4=vel4,
        spin4=spin,
        mass=M,
        name="p2"
    )
    p2.birth_time = p2.pos[0]
    p3 = Particle(
        pos4=np.array([0, - r / 2, - r / 2, r / 2]),
        vel4=vel4,
        spin4=spin,
        mass=M,
        name="p3"
    )
    p3.birth_time = p3.pos[0]
    p4 = Particle(
        pos4=np.array([0, r / 2, r / 2, - r / 2]),
        vel4=vel4,
        spin4=spin,
        mass=M,
        name="p4"
    )
    p4.birth_time = p4.pos[0]
    p5 = Particle(
        pos4=np.array([0, - r / 2, r / 2, - r / 2]),
        vel4=vel4,
        spin4=spin,
        mass=M,
        name="p5"
    )
    p5.birth_time = p5.pos[0]
    p6 = Particle(
        pos4=np.array([0, r / 2, - r / 2, - r / 2]),
        vel4=vel4,
        spin4=spin,
        mass=M,
        name="p6"
    )
    p6.birth_time = p6.pos[0]
    p7 = Particle(
        pos4=np.array([0, - r / 2, - r / 2, - r / 2]),
        vel4=vel4,
        spin4=spin,
        mass=M,
        name="p7"
    )
    p7.birth_time = p7.pos[0]
    p8 = Particle(
        pos4=np.array([0.0, 0, 0, -5 * r]),
        vel4=four_velocity_from_3velocity((0.0, 0.0, 0.0)),
        mass=M,
        spin4=np.array([0.0, 0.0, 0.0, 1.0]),
        name="p8",
    )
    p8.birth_time = p8.pos[0]
    particles = [p0, p1, p2, p3, p4, p5, p6, p7, p8]
    observer_name = "p8"
    dlambda = 10**15
    return particles, observer_name, dlambda
def run_blackhole_demo():
    p1 = Particle(
        pos4=np.array([-1000, 0, 0, 1000]),
        vel4=four_velocity_from_3velocity((0.0, 0.0, 0.0)),
        mass=100,
        spin4=np.array([0.0, 0.0, 1.0, 0.0]),
        name="p1",
    )
    p1.birth_time = p1.pos[0]
    p2 = Particle(
        pos4=np.array([0.0, 0, 0, 0]),
        vel4=four_velocity_from_3velocity((0.0, 0.0, -0.1)),
        mass=5,
        spin4=np.array([0.0, 0.0, 0.0, 1.0]),
        name="p2",
    )
    p2.birth_time = p2.pos[0]
    particles = [p1, p2]
    observer_name = "p2"
    dlambda = 1
    return particles, observer_name, dlambda
def domain_test():
    M = 1
    r0 = 10
    v_c = math.sqrt(M / r0)
    p1 = Particle(
        pos4=np.array([0.0, 0.0, -15 * r0, 0.0]),
        vel4=four_velocity_from_3velocity((v_c / 2, 0.0, 0.0)),
        mass=M,
        spin4=np.array([0.0, 0.5, 0.0, 0.0]),
        name="p1",
    )
    p1.birth_time = p1.pos[0]
    p2 = Particle(
        pos4=np.array([0.0, 0.0, 0.0, 0.0]),
        vel4=four_velocity_from_3velocity((0.0, 0.0, 0.0)),
        mass=0.1,
        spin4=np.array([0.0, -0.4, 0.0, 0.3]),
        name="p2",
    )
    p2.birth_time = p2.pos[0]
    p3 = Particle(
        pos4=np.array([0.0, 0, 0, 10]),
        vel4=four_velocity_from_3velocity((0.0, 0.0, -0.0)),
        mass=0.1,
        spin4=np.array([0.0, 0.0, 0.0, 1.0]),
        name="p3",
    )
    p3.birth_time = p3.pos[0]
    particles = [p1, p2, p3]
    observer_name = "p3"
    dlambda = 1
    return particles, observer_name, dlambda
def initialize_scene(scene_number):
    scenes = {
        1: run_example,
        2: run_blackhole_demo,
        3: run_cube_demo,
        4: domain_test
    }
    try:
        scene_builder = scenes[scene_number]
    except KeyError:
        available = ", ".join(str(number) for number in sorted(scenes))
        raise ValueError(
            f"Unknown scene {scene_number}. Available scenes: {available}"
        )
    return scene_builder()
def ResetScale(particles, ghosts, observer_name, dlambda, R0, T,R,M):
    particles_by_name = {p.name: p for p in particles}
    observer = particles_by_name[observer_name]
    view_events = build_observer_view(observer, particles, ghosts)
    for p in particles:
        p._cache.clear()
    for g in ghosts:
        g._cache.clear()
    events_by_name = {ev['name']: ev for ev in view_events}
    for p in particles + ghosts:
        if p is observer:
            continue
        ev = events_by_name.get(p.name)
        if ev is None:
            continue
        pos = np.asarray(R0 @ ev["x4_obs"], dtype=np.float64)
        vel = np.asarray(R0 @ ev["v4_obs"], dtype=np.float64)
        spin = np.asarray(R0 @ ev["j4_obs"], dtype=np.float64)
        mass = float(ev["src_mass"])
        pos[1:4] *= R
        vel[1:4] *= (R / T)
        spin[0] *= (R * R / T)
        pos[0] *= T
        spin[1:4] *= R
        mass *= M
        p.pos = pos
        p.vel = vel
        p.spin = spin
        p.mass = mass
        p.proper_time = 0.0
        p.pos[0] = - np.linalg.norm(p.pos[1:4])
        p.birth_time = p.pos[0]
        p.spin = Initialize_spin_vector(p.spin, p.vel)
    observer.pos = np.array([0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    observer.vel = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    observer.spin = Initialize_spin_vector(
        np.zeros(4, dtype=np.float64), observer.vel
    )
    observer.proper_time = 0.0
    observer.birth_time = 0.0
    for p in particles:
        p.record()
    for g in ghosts:
        g.record()
    return particles, observer_name, dlambda
def Start():
    pygame.init()
    width, height = 720, 480
    screen = pygame.display.set_mode((width, height))
    pygame.display.set_caption("Black Hole Orbiter")
    clock = pygame.time.Clock()
    particles, observer_name, dlambda = initialize_scene(1)
    ghosts = []
    frame_idx = 0
    observer = {p.name: p for p in particles}[observer_name]
    prev_lambdas = {}
    w_body = np.array([0, 0, 0], dtype=float)
    X = np.array([1.0, 0.0, 0.0])
    Y = np.array([0.0, 0.0, 1.0])
    Z = np.array([0.0, 1.0, 0.0])
    R0 = np.eye(4)
    boost_strength = 0.06
    rot_strength = 0.001
    DomainKey = 0
    return screen, clock, ghosts, frame_idx, observer, prev_lambdas, w_body, X, Y, Z, R0, boost_strength, rot_strength, particles, observer_name, dlambda, width, height, DomainKey
def Update(screen, clock, ghosts, frame_idx, observer, prev_lambdas, w_body, X, Y, Z, R0, boost_strength, rot_strength,
           particles, observer_name, dlambda, width, height, DomainKey):
    keys = pygame.key.get_pressed()
    T01 = 1
    R01 = 1
    M01 = 1
    if keys[pygame.K_t]:    T01 = 2 ** (1 / 12)
    if keys[pygame.K_g]:    T01 = 0.5 ** (1 / 12)
    if keys[pygame.K_y]:    R01 = 2 ** (1 / 12)
    if keys[pygame.K_h]:    R01 = 0.5 ** (1 / 12)
    if keys[pygame.K_u]:    M01 = 2 ** (1 / 12)
    if keys[pygame.K_j]:    M01 = 0.5 ** (1 / 12)
    boost_strength *= R01 / T01
    dlambda *= T01
    observer.mass *= M01
    boost_input = np.zeros(3)
    rot_input = np.zeros(3)
    w_world = (X * w_body[0] + Y * w_body[1] + Z * w_body[2])
    R = lorentz_transform_matrix(0.0, 0.0, 0.0,
                                 w_world[0] * dlambda, w_world[1] * dlambda, w_world[2] * dlambda)
    R0 = R0 @ R
    R3 = np.linalg.inv(R[1:4, 1:4])
    if keys[pygame.K_w]:          boost_input[1] += 1
    if keys[pygame.K_s]:          boost_input[1] -= 1
    if keys[pygame.K_a]:          boost_input[0] -= 1
    if keys[pygame.K_d]:          boost_input[0] += 1
    if keys[pygame.K_SPACE]:      boost_input[2] += 1
    if keys[pygame.K_LSHIFT] or keys[pygame.K_RSHIFT]:
        boost_input[2] -= 1
    if keys[pygame.K_UP]:         rot_input[0] += 1
    if keys[pygame.K_DOWN]:       rot_input[0] -= 1
    if keys[pygame.K_LEFT]:       rot_input[2] += 1
    if keys[pygame.K_RIGHT]:      rot_input[2] -= 1
    if keys[pygame.K_q]:          rot_input[1] += 1
    if keys[pygame.K_e]:          rot_input[1] -= 1
    if np.linalg.norm(boost_input) > 1e-6:
        body_dir = boost_input / np.linalg.norm(boost_input)
        world_dir = body_dir[0] * X + body_dir[1] * Y + body_dir[2] * Z
        boost_vel3 = world_dir * boost_strength
        Boost = boost_matrix_from_3vel(boost_vel3)
        if Relativity:
            observer.vel = Boost @ observer.vel
            observer.spin = Boost @ observer.spin
        else:
            observer.vel = observer.vel.astype(np.float64)
            observer.vel[1:4] += boost_vel3
    if np.linalg.norm(rot_input) > 1e-6:
        body_dir0 = rot_input / np.linalg.norm(rot_input)
        w_body += body_dir0 * rot_strength / dlambda
    X = R3 @ X
    Y = R3 @ Y
    Z = R3 @ Z
    observer.spin = np.array((0.0, w_world[0], w_world[1], w_world[2]))
    if Relativity:
        observer.vel = normalize_4velocity(observer.vel)
        observer.spin = Initialize_spin_vector(observer.spin, observer.vel)
    else:
        observer.vel[0] = 1.0
    view_events, t_obs, particles, ghosts = run_nbody_step(
        particles, ghosts, observer_name, dlambda)
    observer_name = observer.name
    if Relativity and Gravity:
        particles, ghosts = apply_mergers(particles, ghosts)
        observer = rebind_observer(observer, particles)
        ghosts = prune_ghosts(ghosts, observer)
    if Relativity:
        particles, ghosts = rebase_caches(particles, ghosts, observer_name)
    else:
        particles = rebase_newtonian_observer(particles, observer_name)
    screen.fill((0, 0, 0))
    for ev in view_events:
        name = ev['name']
        lam = ev['lambda_src_ret']
        if name in prev_lambdas:
            delta_lambda = lam - prev_lambdas[name]
        else:
            delta_lambda = 0.0
        prev_lambdas[name] = lam
        if delta_lambda < 1e-8:
            delta_lambda = 1e-8
        brightness = min(1.0, delta_lambda * 0.5 / dlambda)
        grey = int(255 * brightness)
        color = (grey, grey, grey)
        size_factor = 1
        x4 = R0 @ ev["x4_obs"]
        Xv, Yv, Zv = x4[1], x4[2], x4[3]
        if Zv > 0.1:
            sx = int(width / 2 + 540 * Xv / Zv)
            sy = int(height / 2 - 540 * Yv / Zv)
            if 0 <= sx < width and 0 <= sy < height:
                dist = max(np.sqrt(Xv * Xv + Yv * Yv + Zv * Zv), 1.0)
                radius = max(1, int(2 + 540 * ev['src_mass'] * size_factor / dist))
                pygame.draw.circle(screen, color, (sx, sy), radius)
    visible_names = {ev['name'] for ev in view_events}
    prev_lambdas = {k: v for k, v in prev_lambdas.items() if k in visible_names}
    pygame.display.flip()
    clock.tick(60)
    frame_idx += 1
    return screen, clock, ghosts, frame_idx, observer, prev_lambdas, w_body, X, Y, Z, R0, boost_strength, rot_strength, particles, observer_name, dlambda, width, height, DomainKey
def play():
    (
        screen,
        clock,
        ghosts,
        frame_idx,
        observer,
        prev_lambdas,
        w_body,
        X,
        Y,
        Z,
        R0,
        boost_strength,
        rot_strength,
        particles,
        observer_name,
        dlambda,
        width,
        height,
        DomainKey,
    ) = Start()
    running = True
    scene_menu = SceneMenu()
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
                continue
            if scene_menu.active:
                requested_scene = scene_menu.handle_event(event)
                if requested_scene is not None:
                    try:
                        (
                            particles,
                            observer_name,
                            dlambda,
                        ) = initialize_scene(requested_scene)
                        particles_by_name = {p.name: p for p in particles}
                        if observer_name not in particles_by_name:
                            raise ValueError(
                                f"Scene {requested_scene} names "
                                f"'{observer_name}' as its observer, "
                                "but that particle was not returned."
                            )
                        observer = particles_by_name[observer_name]
                        ghosts = []
                        frame_idx = 0
                        prev_lambdas = {}
                        w_body = np.array([0.0, 0.0, 0.0])
                        X = np.array([1.0, 0.0, 0.0])
                        Y = np.array([0.0, 0.0, 1.0])
                        Z = np.array([0.0, 1.0, 0.0])
                        R0 = np.eye(4)
                        boost_strength = 0.06
                        rot_strength = 0.001
                        scene_menu.close()
                    except ValueError as error:
                        scene_menu.message = str(error)
            elif event.type == pygame.KEYDOWN and event.key == pygame.K_F1:
                scene_menu.open()
        if not running:
            break
        if scene_menu.active:
            scene_menu.draw(screen)
            pygame.display.flip()
            clock.tick(60)
            continue
        (
            screen,
            clock,
            ghosts,
            frame_idx,
            observer,
            prev_lambdas,
            w_body,
            X,
            Y,
            Z,
            R0,
            boost_strength,
            rot_strength,
            particles,
            observer_name,
            dlambda,
            width,
            height,
            DomainKey,
        ) = Update(
            screen,
            clock,
            ghosts,
            frame_idx,
            observer,
            prev_lambdas,
            w_body,
            X,
            Y,
            Z,
            R0,
            boost_strength,
            rot_strength,
            particles,
            observer_name,
            dlambda,
            width,
            height,
            DomainKey,
        )
    return
if __name__ == "__main__":
    play()
    pygame.quit()
    sys.exit()