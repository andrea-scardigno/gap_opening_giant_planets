"""
Gap opening by a Jupiter-mass planet in a gas disk.

AMUSE: Huayno (star + planet) and Fi (gas) coupled with Bridge. The two radial edges of the disk are boundary zones
(Sigma, v_R and v_phi fixed), and the gas that is bound to the planet is removed inside r_acc_planet, but only after
accretion_start_orbits planet orbits (no sink and no accretion before that). The removed mass and momentum are added
to the planet if planet_accretes is True.
The run can be split over several consecutive executions (on a laptop, a cluster or any batch system): each execution
continues from the last checkpoint found in --run-dir and, if --wall-budget-s is given, stops by itself after that
many seconds. Simply launch the same command again to continue.

Examples:
    python gap.py --quick                                  # low-resolution smoke test, minutes on a laptop
    python gap.py --run-dir runs/gap --ngas 100000 --t-end-yr 10000
    python gap.py --run-dir runs/gap --plots-only          # remake the figures from an existing run

Everything is written to --run-dir:
    plots/        figures, refreshed at the end of every execution
    snapshots/    gas positions every map_every_yr
    checkpoint/   restart files and the diagnostics time series
    params.json   parameters of the run
    DONE          created when t_end is reached
"""
import argparse
import json
import os
import time

import numpy as np
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot
from scipy.spatial import cKDTree

from amuse.units import units, constants, nbody_system
from amuse.ext.orbital_elements import new_binary_from_orbital_elements
from amuse.ext.protodisk import ProtoPlanetaryDisk
from amuse.community.huayno.interface import Huayno
from amuse.community.fi.interface import Fi
from amuse.couple import bridge
from amuse.io import write_set_to_file, read_set_from_file
from amuse.datamodel import Particles


# ---------------------------------------------------------------------------------------------
# Command-line options
# ---------------------------------------------------------------------------------------------
QUICK_NGAS = 20000              # --quick: low resolution, only meant to check that the pipeline works
QUICK_T_END_YR = 25.0           # --quick: ~2 planet orbits (P_planet = 11.9 yr); the gap does NOT open in this time


def parse_args():
    parser = argparse.ArgumentParser(
        description="Gap opening by a Jupiter-mass planet in a 3D SPH disk (AMUSE: Huayno + Fi + Bridge).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--run-dir", default=None,
                        help="output directory (default: runs/gap, or runs/gap_quick with --quick)")
    parser.add_argument("--ngas", type=int, default=None,
                        help=f"number of SPH gas particles (default: 100000, or {QUICK_NGAS} with --quick)")
    parser.add_argument("--t-end-yr", type=float, default=None,
                        help=f"end time in years (default: 10000, or {QUICK_T_END_YR} with --quick)")
    parser.add_argument("--wall-budget-s", type=float, default=None,
                        help="save a checkpoint and stop after this many seconds (default: no limit). "
                             "Run the same command again to continue from the checkpoint")
    parser.add_argument("--quick", action="store_true",
                        help="low-resolution, short run to test the installation and the pipeline")
    parser.add_argument("--plots-only", action="store_true",
                        help="do not simulate: remake the final figures from the checkpoint in --run-dir")
    return parser.parse_args()


ARGS = parse_args()
RUN_DIR = ARGS.run_dir or ("runs/gap_quick" if ARGS.quick else "runs/gap")
JOB_START = time.time()
WALL_BUDGET_S = ARGS.wall_budget_s if ARGS.wall_budget_s is not None else 1e12    # seconds

PLOT_DIR = os.path.join(RUN_DIR, "plots")
SNAP_DIR = os.path.join(RUN_DIR, "snapshots")
CKPT_DIR = os.path.join(RUN_DIR, "checkpoint")


# ---------------------------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------------------------
Mstar = 1.0 | units.MSun
Mplanet = 1.0 | units.MJupiter
a_planet = 5.2 | units.au
Mdisk = 1.0e-3 | units.MSun
Ngas = ARGS.ngas if ARGS.ngas is not None else (QUICK_NGAS if ARGS.quick else 100000)
t_end = (ARGS.t_end_yr if ARGS.t_end_yr is not None else (QUICK_T_END_YR if ARGS.quick else 10000.0)) | units.yr

Rin, Rout = 0.5, 2.0            # disk edges, in units of a_planet
q_out = 60.8                    # Toomre Q at Rout, sets the temperature of ProtoPlanetaryDisk
densitypower = 0.5              # Sigma ~ R^-densitypower
thermalpower = 1.0
hr0 = 0.05                      # nominal h/R of the disk
alpha_bc = 1.0e-3               # Shakura-Sunyaev alpha of the imposed steady accretion flow (Fung & Chiang 2016)
buffer_width = 0.1              # width of the two boundary zones, in units of a_planet (assumption, ~2 h0)
tau_relax_orbits = 1.0          # v_R and v_phi in the boundary zones relax to the steady-disk values over this many
                                # local orbital periods (free parameter; de Val-Borro et al. 2006 use damping times
                                # of a fraction of the orbital period in their wave-damping zones)

steps_per_inner_orbit = 30      # Bridge steps per orbit at Rin * a_planet
checks_every = 1                # drain + boundaries after every Bridge step (the local period at 0.1 r_Hill is ~0.2 yr,
                                # close to dt; use 3 if the python overhead is too large)
checks_per_snap = 24            # snapshot + checkpoint every 24 checks (24 Bridge steps, ~3.4 yr for Rin = 0.5)
map_every_yr = 200.0            # gas positions and Sigma map are saved at this interval
flow_window_orbits = 30         # the meridional flow is averaged over the last 30 planet orbits

# Gas that is bound to the planet inside r_acc_planet is removed from the simulation (see drain_bound_gas)
planet_accretes = True          # True: the removed mass and momentum go to the planet. False: the planet mass is fixed
accretion_start_orbits = 100    # planet orbits with NO sink and NO accretion at the beginning: the gap opens first
softening_planet_rhill = 0.1    # Plummer softening of the planet seen by the gas, in r_Hill
r_acc_planet_rhill = 0.33        # drain radius, in r_Hill. Free parameter: test 0.05, 0.1 and 0.2, keep it >= softening

# Artificial viscosity of Fi
alpha_av, beta_av = 0.021, 0.042


# ---------------------------------------------------------------------------------------------
# Derived quantities
# ---------------------------------------------------------------------------------------------
def orbital_period(Mtot, a):
    return (((4 * np.pi**2) * a**3) / (constants.G * Mtot)).sqrt()


Pplanet = orbital_period(Mstar + Mplanet, a_planet)
Pinner = orbital_period(Mstar, Rin * a_planet)
dt = Pinner / steps_per_inner_orbit             # Bridge time step
dt_check = checks_every * dt
n_checks_total = int(np.ceil(t_end.value_in(units.yr) / dt_check.value_in(units.yr)))
t_accretion_start = accretion_start_orbits * Pplanet                    # the sink is switched on at this time
k_accretion_start = int(np.ceil(t_accretion_start.value_in(units.yr) / dt_check.value_in(units.yr)))

converter = nbody_system.nbody_to_si(Mstar, a_planet)    # 1 nbody length = a_planet, 1 nbody mass = Mstar
r_hill = a_planet * ((1.0 | units.MJupiter) / (3 * Mstar)) ** (1 / 3)
softening_planet = softening_planet_rhill * r_hill
r_acc_planet = r_acc_planet_rhill * r_hill
inner_radius_plot = Rin * a_planet
inner_radius_plot_au = inner_radius_plot.value_in(units.au)

a_au = a_planet.value_in(units.au)
r_hill_au = r_hill.value_in(units.au)
softening_planet_au = softening_planet.value_in(units.au)
r_acc_planet_au = r_acc_planet.value_in(units.au)
h0 = hr0 * a_au                                  # scale height at the planet [au]
c0 = hr0 * (constants.G * Mstar / a_planet).sqrt().value_in(units.kms)    # sound speed at the planet [km/s]

m_gas = (Mdisk / Ngas).value_in(units.MSun)      # mass of one gas particle
to_cgs = (1 | units.MSun / units.au**2).value_in(units.g / units.cm**2)
Sigma0 = Mdisk / (2 * np.pi * a_planet**2 * (2 / 3) * (Rout**1.5 - Rin**1.5))      # unperturbed Sigma at a_planet
Sigma0_cgs = Sigma0.value_in(units.g / units.cm**2)
rho0 = Sigma0.value_in(units.MSun / units.au**2) / (np.sqrt(2 * np.pi) * h0)       # midplane density at a_planet [Msun/au^3]

# annuli of the radial Sigma profile (wider than the disk, to see it spread)
r_edges = np.linspace(0.5 * Rin * a_au, 1.5 * Rout * a_au, 41)
r_centres = 0.5 * (r_edges[1:] + r_edges[:-1])
r_area = np.pi * (r_edges[1:]**2 - r_edges[:-1]**2)

# bins of the meridional flow, in units of h0: x = (R - a_planet) / h0, z = |z| / h0
# Do not change these on a restart: the saved diagnostics have the shape of the old bins.
# Bins much smaller than the SPH smoothing length (h/H ~ 0.5 for 200k particles) only add noise.
flow_half_width, flow_z_max, flow_bin = 4.0, 3.0, 0.25
flow_min_total = 2000           # a bin needs this many particles (summed over the window) to get an arrow:
                                # the noise on the mean velocity is ~ c0 / sqrt(n), i.e. ~2% of c0 for 2000
flow_x_edges = np.linspace(-flow_half_width, flow_half_width, int(round(2 * flow_half_width / flow_bin)) + 1)
flow_z_edges = np.linspace(0.0, flow_z_max, int(round(flow_z_max / flow_bin)) + 1)


# ---------------------------------------------------------------------------------------------
# Diagnostics
# ---------------------------------------------------------------------------------------------
def disk_state(bodies, t=None):
    """Numbers that tell whether the disk is stable. Annulus for h/r: 0.8-1.2 a_planet."""
    s = bodies[bodies.name == "star"][0]
    p = bodies[bodies.name == "planet"][0]
    g = bodies[bodies.name == "gas"]
    x = (g.x - s.x).value_in(units.au)           # gas positions relative to the star
    y = (g.y - s.y).value_in(units.au)
    z = (g.z - s.z).value_in(units.au)
    R = np.hypot(x, y)
    r = np.sqrt(R**2 + z**2)
    GM = (constants.G * s.mass).value_in(units.au**3 / units.yr**2)
    v2 = ((g.vx - s.vx)**2 + (g.vy - s.vy)**2 + (g.vz - s.vz)**2).value_in(units.au**2 / units.yr**2)
    unbound = np.mean(0.5 * v2 - GM / r > 0)     # fraction of gas not bound to the star

    ann = (R > 0.8 * a_au) & (R < 1.2 * a_au)
    zr = z[ann] / R[ann]
    hr_z = 1.4826 * np.median(np.abs(zr - np.median(zr)))      # h/r from the vertical spread of the particles
    u = g.u.value_in(units.au**2 / units.yr**2)
    hr_u = np.mean(np.sqrt(u[ann]) / np.sqrt(GM / R[ann]))     # h/r from the temperature, cs = sqrt(u); similar to hr_z
    sep = np.sqrt(((p.position - s.position).value_in(units.au)**2).sum())

    label = "" if t is None else f"t = {t.value_in(units.yr):8.3f} yr | "
    print(f"{label}median R/a = {np.median(R) / a_au:.3f} | 5-95% R/a = {np.percentile(R, 5) / a_au:.2f}-"
          f"{np.percentile(R, 95) / a_au:.2f} | unbound = {unbound:.3f} | h/r(z) = {hr_z:.3f} | "
          f"h/r(u) = {hr_u:.3f} | planet-star = {sep / a_au:.4f} a", flush=True)
    return dict(hr_z=hr_z, unbound=unbound)


def sph_h_over_H(N, rin, rout, hr, n_ngb=64):
    """Estimate of h/H at R = a_planet for Sigma ~ R^-1/2 (h = SPH smoothing length, H = scale height).
    Assumption: h = 1/2 of the radius of the sphere that contains n_ngb neighbours."""
    Sigma_p = 1.0 / (2 * np.pi * (2 / 3) * (rout**1.5 - rin**1.5))     # surface density at the planet, total mass = 1
    rho = Sigma_p / (np.sqrt(2 * np.pi) * hr)
    return 0.5 * (3 * n_ngb / (N * 4 * np.pi * rho)) ** (1 / 3) / hr


def make_snapshot(bodies, t):
    """Gas and planet positions relative to the star [au]."""
    s = bodies[bodies.name == "star"][0]
    p = bodies[bodies.name == "planet"][0]
    g = bodies[bodies.name == "gas"]
    return dict(
        t=t.value_in(units.yr),
        gas=np.column_stack([(g.x - s.x).value_in(units.au),
                             (g.y - s.y).value_in(units.au),
                             (g.z - s.z).value_in(units.au)]),
        planet=np.array([(p.x - s.x).value_in(units.au),
                         (p.y - s.y).value_in(units.au)]),
    )


def sigma_profile(gas_xyz):
    """Surface density [g/cm^2] from the particle counts in the annuli."""
    R = np.hypot(gas_xyz[:, 0], gas_xyz[:, 1])
    counts, _ = np.histogram(R, bins=r_edges)
    return counts * m_gas / r_area * to_cgs


def sigma_gap(snap):
    """Mean Sigma [g/cm^2] in the annulus a_planet +/- 2 r_Hill, without the azimuthal range of +/- 2 r_Hill
    around the planet (Fung & Chiang 2016, Sec. 2.3)."""
    g, p = snap["gas"], snap["planet"]
    R = np.hypot(g[:, 0], g[:, 1])
    dphi = np.angle(np.exp(1j * (np.arctan2(g[:, 1], g[:, 0]) - np.arctan2(p[1], p[0]))))
    D = 2 * r_hill_au
    inside = (np.abs(R - a_au) < D) & (np.abs(dphi) > D / a_au)
    area = (np.pi - D / a_au) * ((a_au + D)**2 - (a_au - D)**2)
    return inside.sum() * m_gas / area * to_cgs


def meridional_bins(bodies):
    """Per (R, |z|) bin: number of gas particles and sums of v_R and v_z [km/s]. The lower half of the disk is
    folded onto the upper one (z -> |z|, v_z -> sign(z) v_z), so a positive v_z points away from the midplane."""
    s = bodies[bodies.name == "star"][0]
    g = bodies[bodies.name == "gas"]
    x = (g.x - s.x).value_in(units.au)
    y = (g.y - s.y).value_in(units.au)
    z = (g.z - s.z).value_in(units.au)
    R = np.hypot(x, y)
    vR = ((g.vx - s.vx).value_in(units.kms) * x + (g.vy - s.vy).value_in(units.kms) * y) / R
    vz = np.sign(z) * (g.vz - s.vz).value_in(units.kms)
    xr, zr = (R - a_au) / h0, np.abs(z) / h0
    bins = [flow_x_edges, flow_z_edges]
    n = np.histogram2d(xr, zr, bins=bins)[0]
    sum_vR = np.histogram2d(xr, zr, bins=bins, weights=vR)[0]
    sum_vz = np.histogram2d(xr, zr, bins=bins, weights=vz)[0]
    return n, sum_vR, sum_vz


def new_diag():
    keys = ("t", "m_planet", "m_star", "drained_planet", "n_gas", "hr_z", "unbound", "depth", "profile",
            "flow_n", "flow_vR", "flow_vz")
    return {k: [] for k in keys}


def record(diag, bodies, t, m_planet_MJ, m_star_MSun, drained_MJ):
    """Store the diagnostics of the current state in `diag`. Returns the snapshot.
    drained_MJ is the total gas mass drained by the planet so far."""
    snap = make_snapshot(bodies, t)
    state = disk_state(bodies, t)
    n, sum_vR, sum_vz = meridional_bins(bodies)
    diag["t"].append(snap["t"])
    diag["m_planet"].append(m_planet_MJ)
    diag["m_star"].append(m_star_MSun)
    diag["drained_planet"].append(drained_MJ)
    diag["n_gas"].append(len(snap["gas"]))
    diag["hr_z"].append(state["hr_z"])
    diag["unbound"].append(state["unbound"])
    diag["depth"].append(sigma_gap(snap) / Sigma0_cgs)
    diag["profile"].append(sigma_profile(snap["gas"]))
    diag["flow_n"].append(n)
    diag["flow_vR"].append(sum_vR)
    diag["flow_vz"].append(sum_vz)
    return snap


# ---------------------------------------------------------------------------------------------
# Surface density map (SPH kernel projection)
# ---------------------------------------------------------------------------------------------
def column_kernel_table(n_q=401, n_z=801):
    """Cubic spline kernel (Monaghan & Lattanzio 1985, support 2h) integrated along the line of sight.
    Returns q and F(q): the 2D kernel is F(R / h) / h^2, normalised to 1 over the plane."""
    q = np.linspace(0.0, 2.0, n_q)
    zeta = np.linspace(-2.0, 2.0, n_z)
    s = np.sqrt(q[:, None]**2 + zeta[None, :]**2)
    f = np.where(s < 1, 1 - 1.5 * s**2 + 0.75 * s**3, np.where(s < 2, 0.25 * (2 - s)**3, 0.0))
    F = f.sum(axis=1) * (zeta[1] - zeta[0]) / np.pi
    assert abs((F * 2 * np.pi * q).sum() * (q[1] - q[0]) - 1) < 1e-2, "kernel is not normalised"
    return q, F


def sigma_map(gas_xyz, center=(0.0, 0.0), lim=15.0, npix=1500, n_ngb=64):
    """SPH surface density map [g/cm^2]; every particle is spread over its own smoothing length."""
    # smoothing length: support radius 2h = distance to the n_ngb-th neighbour (same assumption as sph_h_over_H)
    dist, _ = cKDTree(gas_xyz).query(gas_xyz, k=n_ngb + 1)     # the first neighbour is the particle itself
    dx = 2 * lim / npix
    h = np.maximum(dist[:, -1] / 2.0, dx)                       # a particle must cover at least a few pixels
    q_tab, F_tab = column_kernel_table()

    xc = center[0] - lim + (np.arange(npix) + 0.5) * dx         # pixel centres
    yc = center[1] - lim + (np.arange(npix) + 0.5) * dx
    img = np.zeros((npix, npix))                                # [Msun / au^2]
    for xi, yi, hi in zip(gas_xyz[:, 0], gas_xyz[:, 1], h):
        i0 = max(int((xi - 2 * hi - xc[0]) / dx), 0)
        i1 = min(int((xi + 2 * hi - xc[0]) / dx) + 2, npix)
        j0 = max(int((yi - 2 * hi - yc[0]) / dx), 0)
        j1 = min(int((yi + 2 * hi - yc[0]) / dx) + 2, npix)
        if i0 >= i1 or j0 >= j1:
            continue
        q = np.hypot(xc[None, i0:i1] - xi, yc[j0:j1, None] - yi) / hi
        img[j0:j1, i0:i1] += m_gas * np.interp(q, q_tab, F_tab, right=0.0) / hi**2
    return img * to_cgs, h


# ---------------------------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------------------------
def time_tag(t_yr):
    return f"t{int(round(t_yr)):05d}yr"


def plot_system(bodies, filename, title=""):
    s = bodies[bodies.name == "star"][0]
    p = bodies[bodies.name == "planet"][0]
    g = bodies[bodies.name == "gas"]
    fig, ax = pyplot.subplots(1, 2, figsize=(13, 5))
    ax[0].scatter(g.x.value_in(units.au), g.y.value_in(units.au), c="k", s=0.3)
    ax[0].scatter(p.x.value_in(units.au), p.y.value_in(units.au), c="b", s=30, label="planet")
    ax[0].scatter(s.x.value_in(units.au), s.y.value_in(units.au), c="y", edgecolors="k", marker="*",
                  s=250, label="star")
    ax[0].set_xlim(-15, 15); ax[0].set_ylim(-15, 15); ax[0].set_aspect("equal")
    ax[0].set_xlabel("x [au]"); ax[0].set_ylabel("y [au]"); ax[0].legend()
    R = np.hypot((g.x - s.x).value_in(units.au), (g.y - s.y).value_in(units.au))
    ax[1].scatter(R, (g.z - s.z).value_in(units.au), c="k", s=0.3)
    ax[1].set_xlim(0, 15); ax[1].set_ylim(-3, 3)
    ax[1].set_xlabel("R [au]"); ax[1].set_ylabel("z [au]")
    fig.suptitle(title)
    fig.savefig(filename, dpi=150, bbox_inches="tight")
    pyplot.close(fig)


def plot_sigma_map(snap, filename, center=(0.0, 0.0), lim=15.0, npix=1500, vmin=None, vmax=None,
                   r_min=inner_radius_plot_au):
    """log10(Sigma / Sigma_0) of one snapshot. Sigma_0 = unperturbed Sigma at a_planet.
    Pixels closer than r_min [au] to the star are masked, so they do not enter the colour scale."""
    sigma, h = sigma_map(snap["gas"], center, lim, npix)
    print(f"   Sigma map: smoothing length median = {np.median(h):.3f} au, min = {h.min():.3f} au", flush=True)
    extent = [center[0] - lim, center[0] + lim, center[1] - lim, center[1] + lim]

    dx = 2 * lim / npix
    xc = center[0] - lim + (np.arange(npix) + 0.5) * dx          # pixel centres
    yc = center[1] - lim + (np.arange(npix) + 0.5) * dx
    R_pix = np.hypot(xc[None, :], yc[:, None])                   # distance from the star, which sits at (0, 0)
    log_sigma = np.log10(np.ma.masked_less_equal(sigma, 0) / Sigma0_cgs)
    log_sigma = np.ma.masked_where(R_pix < r_min, log_sigma)

    cmap = pyplot.get_cmap("inferno").copy()
    cmap.set_bad("lightgrey")                                    # masked pixels

    fig, ax = pyplot.subplots(figsize=(8, 7))
    im = ax.imshow(log_sigma, origin="lower", extent=extent, cmap=cmap, vmin=vmin, vmax=vmax,
                   interpolation="nearest")
    ax.scatter(0, 0, c="y", edgecolors="k", marker="*", s=250)
    ax.scatter(snap["planet"][0], snap["planet"][1], c="c", edgecolors="k", s=40)
    ax.set_xlim(extent[0], extent[1]); ax.set_ylim(extent[2], extent[3])
    ax.set_xlabel("x [au]"); ax.set_ylabel("y [au]")
    ax.set_title(f"t = {snap['t']:.2f} yr")
    fig.colorbar(im, label=r"$\log_{10}(\Sigma / \Sigma_0)$")
    fig.savefig(filename, dpi=300, bbox_inches="tight")
    pyplot.close(fig)


def plot_meridional_flow(diag, filename, vmin=-3.5, vmax=0.5):
    """Meridional flow as in Fig. 4 of Fung & Chiang (2016), averaged over the last flow_window_orbits planet orbits.
    Arrows: azimuthally averaged (v_R, v_z), length proportional to speed (speeds in units of the sound speed c0).
    Colour: log10(rho / rho_0). Lengths in units of h0. Arrows within 0.5 r_Hill of the planet are omitted, and so
    are the bins with fewer than flow_min_total particles in the whole window."""
    t = np.array(diag["t"])
    window = t >= t[-1] - flow_window_orbits * Pplanet.value_in(units.yr)
    n_snap = int(window.sum())
    n_sum = np.array(diag["flow_n"])[window].sum(axis=0)
    mean_vR = np.array(diag["flow_vR"])[window].sum(axis=0) / np.maximum(n_sum, 1)
    mean_vz = np.array(diag["flow_vz"])[window].sum(axis=0) / np.maximum(n_sum, 1)

    # mean density in the window: particles of the ring (both halves of the disk) over the volume of the ring
    R1 = a_au + flow_x_edges[:-1] * h0
    R2 = a_au + flow_x_edges[1:] * h0
    volume = np.pi * (R2**2 - R1**2) * 2 * flow_bin * h0                  # [au^3]
    rho = n_sum / n_snap * m_gas / volume[:, None]                         # [Msun/au^3]
    log_rho = np.log10(np.ma.masked_less_equal(rho, 0) / rho0)

    xc = 0.5 * (flow_x_edges[1:] + flow_x_edges[:-1])
    zc = 0.5 * (flow_z_edges[1:] + flow_z_edges[:-1])
    X, Z = np.meshgrid(xc, zc, indexing="ij")
    U, V = mean_vR / c0, mean_vz / c0
    ok = (n_sum >= flow_min_total) & (np.hypot(X, Z) > 0.5 * r_hill_au / h0)

    fig, ax = pyplot.subplots(figsize=(12, 4.6))
    im = ax.pcolormesh(flow_x_edges, flow_z_edges, log_rho.T, cmap="viridis", vmin=vmin, vmax=vmax)
    title = f"t = {t[window][0]:.0f}-{t[-1]:.0f} yr ({n_snap} snapshots)"
    if ok.any():
        speed_max = np.hypot(U[ok], V[ok]).max()
        ax.quiver(X[ok], Z[ok], U[ok], V[ok], angles="xy", scale_units="xy",
                  scale=speed_max / (1.2 * flow_bin), color="w", width=0.002)
        title += f"   (longest arrow = {speed_max:.2f} $c_0$)"
    ax.add_patch(pyplot.Circle((0, 0), r_hill_au / h0, fill=False, ls=":", color="w"))    # Hill sphere
    ax.scatter(0, 0, c="r", s=40, zorder=5)                                                # planet
    ax.set_aspect("equal")
    ax.set_xlim(-flow_half_width, flow_half_width); ax.set_ylim(0, flow_z_max)
    ax.set_xlabel(r"$(R - R_p)\,/\,h_0$"); ax.set_ylabel(r"$z\,/\,h_0$")
    ax.set_title(title)
    fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02, label=r"$\log_{10}(\rho / \rho_0)$")
    fig.savefig(filename, dpi=200, bbox_inches="tight")
    pyplot.close(fig)


def plot_sigma_evolution(diag, filename):
    t = np.array(diag["t"])
    profiles = np.array(diag["profile"])
    fig, ax = pyplot.subplots(1, 2, figsize=(13, 4.5))
    colors = pyplot.cm.viridis(np.linspace(0, 1, len(t)))
    for s, c in zip(profiles, colors):
        ax[0].plot(r_centres / a_au, s, color=c, lw=0.8)
        ax[1].plot(r_centres / a_au, np.divide(s, profiles[0], out=np.full_like(s, np.nan), where=profiles[0] > 0),
                   color=c, lw=0.8)
    for a in ax:
        a.axvline(1, c="r", ls=":")
        a.set_xlabel("R / a_planet")
    ax[0].set_ylabel(r"$\Sigma$ [g/cm$^2$]")
    ax[1].set_ylabel(r"$\Sigma / \Sigma_0$"); ax[1].set_yscale("log")
    sm = pyplot.cm.ScalarMappable(cmap="viridis", norm=pyplot.Normalize(t[0], max(t[-1], t[0] + 1e-9)))
    fig.colorbar(sm, ax=ax, label="t [yr]")
    fig.savefig(filename, dpi=150, bbox_inches="tight")
    pyplot.close(fig)


def plot_gap_depth(diag, filename):
    fig, ax = pyplot.subplots(figsize=(7, 4.5))
    ax.semilogy(np.array(diag["t"]) / Pplanet.value_in(units.yr), diag["depth"])
    ax.set_xlabel("time [planet orbits]"); ax.set_ylabel(r"$\Sigma_{gap} / \Sigma_0$")
    fig.savefig(filename, dpi=150, bbox_inches="tight")
    pyplot.close(fig)


def plot_diagnostics(diag, filename):
    t = np.array(diag["t"])
    fig, ax = pyplot.subplots(2, 2, figsize=(11, 7), sharex=True)
    ax[0, 0].plot(t, diag["drained_planet"]); ax[0, 0].set_ylabel(r"gas drained by the planet [M$_J$]")
    ax[0, 1].plot(t, diag["n_gas"]); ax[0, 1].set_ylabel("gas particles")
    ax[1, 0].plot(t, diag["hr_z"]); ax[1, 0].axhline(hr0, c="k", ls=":"); ax[1, 0].set_ylabel("h/r (from z)")
    ax[1, 1].plot(t, diag["unbound"]); ax[1, 1].set_ylabel("unbound fraction")
    ax[1, 0].set_xlabel("t [yr]"); ax[1, 1].set_xlabel("t [yr]")
    fig.savefig(filename, dpi=150, bbox_inches="tight")
    pyplot.close(fig)


def make_plots(bodies, diag, snap):
    """Refresh the summary plots (called at the end of every execution)."""
    plot_sigma_evolution(diag, os.path.join(PLOT_DIR, "sigma_evolution.png"))
    plot_gap_depth(diag, os.path.join(PLOT_DIR, "gap_depth.png"))
    plot_diagnostics(diag, os.path.join(PLOT_DIR, "diagnostics.png"))
    plot_meridional_flow(diag, os.path.join(PLOT_DIR, "meridional_flow_final.png"))
    plot_system(bodies, os.path.join(PLOT_DIR, "system_final.png"), f"t = {snap['t']:.2f} yr")
    plot_sigma_map(snap, os.path.join(PLOT_DIR, "sigma_map_final.png"))
    plot_sigma_map(snap, os.path.join(PLOT_DIR, "sigma_map_planet_zoom_final.png"),
                   center=(snap["planet"][0], snap["planet"][1]), lim=3.0)


# ---------------------------------------------------------------------------------------------
# Checkpoints
# ---------------------------------------------------------------------------------------------
def save_checkpoint(bodies, state):
    """Two slots, used alternately. The json file is written last and marks the slot as valid,
    so a job killed during the write never damages the previous checkpoint."""
    slot = state["n_saved"] % 2
    state["n_saved"] += 1
    base = os.path.join(CKPT_DIR, f"slot{slot}")
    for ext in (".json", ".amuse"):
        if os.path.exists(base + ext):
            os.remove(base + ext)
    write_set_to_file(bodies, base + ".amuse", "amuse")
    with open(base + ".json.tmp", "w") as f:
        json.dump(state, f)
    os.replace(base + ".json.tmp", base + ".json")


def load_checkpoint():
    """Most recent valid checkpoint as (bodies, state), or (None, None) if there is none."""
    found = []
    for slot in (0, 1):
        base = os.path.join(CKPT_DIR, f"slot{slot}")
        if os.path.exists(base + ".json") and os.path.exists(base + ".amuse"):
            with open(base + ".json") as f:
                found.append((base, json.load(f)))
    for base, state in sorted(found, key=lambda c: c[1]["k_done"], reverse=True):
        try:
            try:
                bodies = read_set_from_file(base + ".amuse", "amuse", close_file=True)
            except TypeError:                                    # versions without close_file
                bodies = read_set_from_file(base + ".amuse", "amuse").copy()
            return bodies, state
        except Exception as err:
            print(f"Could not read {base}.amuse ({err}), trying the other slot", flush=True)
    return None, None


def save_diagnostics(diag):
    path = os.path.join(CKPT_DIR, "diagnostics.npz")
    np.savez(path + ".tmp.npz", **{k: np.array(v) for k, v in diag.items()})
    os.replace(path + ".tmp.npz", path)


def load_diagnostics(t_max):
    """Diagnostics up to t_max [yr]; entries written after the checkpoint we restart from are dropped."""
    d = np.load(os.path.join(CKPT_DIR, "diagnostics.npz"))
    keep = d["t"] <= t_max + 1e-6
    return {k: list(d[k][keep]) for k in d.files}


# ---------------------------------------------------------------------------------------------
# Radial boundary conditions
# Fung, Shi & Chiang (2014) fix Sigma, v_R and Omega at both radial edges to the values of a steady accretion disk
# (their Eqs. 9-11); Fung & Chiang (2016) use the same fixed boundaries in 3D. SPH has no ghost cells, so the two
# edges of the disk are zones where the number of particles is set to the Sigma profile. The velocities of the
# particles in the zones are NOT reset at once: v_R and v_phi relax exponentially to the boundary values over
# tau_relax_orbits local orbital periods, so gas that enters a zone with v_R != 0 is not stopped abruptly.
# Gas that leaves [Rin, Rout] is removed. Particles injected in a zone start with the boundary values.
# ---------------------------------------------------------------------------------------------
GM = (constants.G * (Mstar + Mplanet)).value_in(units.au**3 / units.yr**2)
Sigma0_msun_au2 = Sigma0.value_in(units.MSun / units.au**2)
rng = np.random.default_rng()
zones = ((Rin, Rin + buffer_width), (Rout - buffer_width, Rout))       # in units of a_planet


def zone_target(r1, r2):
    """Number of gas particles in the zone r1 < R / a_planet < r2 for Sigma = Sigma0 (R / a_planet)^-1/2."""
    mass = Sigma0_msun_au2 * 2 * np.pi * a_au**2 * (2 / 3) * (r2**1.5 - r1**1.5)
    return int(round(mass / m_gas))


def boundary_velocity_polar(R):
    """Boundary values (v_R, v_phi) [au/yr] at cylindrical radius R [au]: v_R (Eq. 10) and v_phi (Eq. 11 of
    Fung et al. 2014). For v_phi the factor 1 - 2.5 (h/R)^2 of the 3D midplane is used, as in the initial conditions."""
    vK = np.sqrt(GM / R)
    vR = -1.5 * alpha_bc * hr0**2 * vK
    vphi = np.sqrt(1 - 2.5 * hr0**2) * vK
    return vR, vphi


def polar_to_cartesian(vR, vphi, phi):
    """(v_R, v_phi) at azimuth phi -> Cartesian (vx, vy)."""
    return vR * np.cos(phi) - vphi * np.sin(phi), vR * np.sin(phi) + vphi * np.cos(phi)


def boundary_velocity(R, phi):
    """Cartesian (vx, vy) [au/yr] of the boundary values, used for the particles injected in the zones."""
    vR, vphi = boundary_velocity_polar(R)
    return polar_to_cartesian(vR, vphi, phi)


def new_zone_particles(n, r1, r2, star):
    """n gas particles in the zone r1 < R / a_planet < r2, with the boundary values of Sigma, v_R and v_phi."""
    R = (r1**1.5 + rng.random(n) * (r2**1.5 - r1**1.5))**(2 / 3) * a_au      # Sigma ~ R^-1/2
    phi = 2 * np.pi * rng.random(n)
    vx, vy = boundary_velocity(R, phi)
    p = Particles(n)
    p.name = "gas"
    p.mass = m_gas | units.MSun
    p.x = (star.x.value_in(units.au) + R * np.cos(phi)) | units.au
    p.y = (star.y.value_in(units.au) + R * np.sin(phi)) | units.au
    p.z = rng.normal(0.0, hr0 * R) | units.au                                 # Gaussian, H = (h/R) R
    p.vx = (star.vx.value_in(units.au / units.yr) + vx) | units.au / units.yr
    p.vy = (star.vy.value_in(units.au / units.yr) + vy) | units.au / units.yr
    p.vz = 0.0 | units.au / units.yr
    p.u = (hr0**2 * GM / R) | units.au**2 / units.yr**2                       # c_s^2 = (h/R)^2 v_K^2
    return p


def apply_boundaries(hydro, bodies, star, dt_yr):
    """Called after every Bridge step block (dt_yr = time since the previous call, in yr). Removes the gas outside
    [Rin, Rout], sets the particle number of the two zones to the Sigma profile (random removal or injection) and
    relaxes v_R and v_phi of the particles in the zones towards the boundary values:
        v <- v + (v_boundary - v) * (1 - exp(-dt / tau)),   tau = tau_relax_orbits * P_orb(R)
    with P_orb the Keplerian period at the particle's own radius. v_z is left untouched."""
    gas = hydro.gas_particles
    xs, ys = star.x.value_in(units.au), star.y.value_in(units.au)
    vxs, vys = star.vx.value_in(units.au / units.yr), star.vy.value_in(units.au / units.yr)
    x, y = gas.x.value_in(units.au) - xs, gas.y.value_in(units.au) - ys
    R, phi = np.hypot(x, y), np.arctan2(y, x)

    remove = (R < Rin * a_au) | (R > Rout * a_au)
    new = []
    for r1, r2 in zones:
        zone = (R >= r1 * a_au) & (R < r2 * a_au)
        n_extra = int(zone.sum()) - zone_target(r1, r2)
        if n_extra > 0:
            remove[rng.choice(np.where(zone)[0], n_extra, replace=False)] = True
        elif n_extra < 0:
            new.append(new_zone_particles(-n_extra, r1, r2, star))
        keep = zone & ~remove
        if keep.any():
            idx = np.where(keep)[0]
            sub = gas[idx]
            Rk, phik = R[idx], phi[idx]
            # current velocity of the particles relative to the star, in polar components
            vx_rel = sub.vx.value_in(units.au / units.yr) - vxs
            vy_rel = sub.vy.value_in(units.au / units.yr) - vys
            vz = sub.vz.value_in(units.au / units.yr)            # vz is left untouched
            vR = vx_rel * np.cos(phik) + vy_rel * np.sin(phik)
            vphi = -vx_rel * np.sin(phik) + vy_rel * np.cos(phik)
            # exponential relaxation towards the boundary values, tau = tau_relax_orbits local orbital periods
            vR_b, vphi_b = boundary_velocity_polar(Rk)
            tau = tau_relax_orbits * 2 * np.pi * np.sqrt(Rk**3 / GM)         # [yr]
            w = 1.0 - np.exp(-dt_yr / tau)
            vx, vy = polar_to_cartesian(vR + w * (vR_b - vR), vphi + w * (vphi_b - vphi), phik)
            # Fi can only set the full velocity vector, not a single component
            sub.velocity = np.column_stack((vxs + vx, vys + vy, vz)) | units.au / units.yr

    if remove.any():
        removed = gas[remove].copy()
        gas.remove_particles(removed)
        bodies.remove_particles(removed)                 # keep the local copy consistent
    for p in new:
        gas.add_particles(p)
        bodies.add_particles(p)


# ---------------------------------------------------------------------------------------------
# Gas drained by the planet
# If nothing is removed, the gas that falls into the Hill sphere piles up in the softened potential (isothermal gas,
# nothing stops the collapse) and the time step of Fi drops. So the gas that is inside r_acc_planet AND bound to the
# planet is removed. Unbound gas that only passes through the region is not touched.
# With planet_accretes the removed mass and momentum are added to the planet (add_to_planet), otherwise the planet
# mass stays at Mplanet, as in the papers without accretion. r_Hill, r_acc_planet and the softening are computed once
# with the initial mass and are not updated while the planet grows.
# ---------------------------------------------------------------------------------------------
def drain_bound_gas(gas, planet):
    """Remove the gas inside r_acc_planet that is bound to the planet. Bound means: kinetic energy in the frame of the
    planet + softened potential of the planet < 0 (same softening that Huayno gets, see main).
    Returns the removed particles (empty if there are none)."""
    d = (gas.position - planet.position).value_in(units.au)
    r = np.sqrt((d**2).sum(axis=1))
    near = r < r_acc_planet_au
    if not near.any():
        return Particles()
    candidates = gas[near]
    v2 = ((candidates.velocity - planet.velocity).value_in(units.au / units.yr)**2).sum(axis=1)
    GM_p = (constants.G * planet.mass).value_in(units.au**3 / units.yr**2)       # current mass, it can grow
    energy = 0.5 * v2 - GM_p / np.sqrt(r[near]**2 + softening_planet_au**2)
    bound = candidates[energy < 0.0]
    if len(bound) == 0:
        return Particles()
    drained = bound.copy()                               # the copy stays valid after the removal
    gas.remove_particles(bound)
    return drained


def add_to_planet(planet, drained):
    """Add the drained gas to the planet. Mass and momentum are conserved, the position is the mass-weighted mean."""
    dm = drained.mass.sum()
    m_new = planet.mass + dm
    planet.position = (planet.mass * planet.position + dm * drained.center_of_mass()) / m_new
    planet.velocity = (planet.mass * planet.velocity + drained.total_momentum()) / m_new
    planet.mass = m_new


# ---------------------------------------------------------------------------------------------
# Initial conditions
# ---------------------------------------------------------------------------------------------
def build_system():
    bodies = new_binary_from_orbital_elements(Mstar, Mplanet, a_planet, 0.0, G=constants.G)    # circular orbit
    bodies[0].name = "star"
    bodies[1].name = "planet"

    disk = ProtoPlanetaryDisk(Ngas, convert_nbody=converter, densitypower=densitypower, Rmin=Rin, Rmax=Rout,
                              q_out=q_out, discfraction=Mdisk.value_in(units.MSun) / Mstar.value_in(units.MSun),
                              gamma=1.0, thermalpower=thermalpower).result
    disk.move_to_center()
    disk.velocity = disk.velocity * np.sqrt(1 - 2.5 * hr0**2)      # pressure support
    disk.position += bodies[0].position                             # centre the disk on the star
    disk.velocity += bodies[0].velocity
    disk.name = "gas"
    bodies.add_particles(disk)
    return bodies


# ---------------------------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------------------------
def main():
    for folder in (PLOT_DIR, SNAP_DIR, CKPT_DIR):
        os.makedirs(folder, exist_ok=True)

    if ARGS.plots_only:
        # No simulation: the figures are rebuilt from the last checkpoint and the saved diagnostics
        bodies, state = load_checkpoint()
        if bodies is None:
            raise SystemExit(f"No checkpoint found in {CKPT_DIR}: nothing to plot.")
        t_now = state["k_done"] * dt_check
        diag = load_diagnostics(t_now.value_in(units.yr))
        make_plots(bodies, diag, make_snapshot(bodies, t_now))
        print(f"Figures remade in {PLOT_DIR} (t = {t_now.value_in(units.yr):.2f} yr).", flush=True)
        return

    if os.path.exists(os.path.join(RUN_DIR, "DONE")):
        print("Run already finished (DONE file found).", flush=True)
        return

    # --- fresh start or restart
    bodies, state = load_checkpoint()
    restart = bodies is not None
    if restart:
        assert state["Ngas"] == Ngas, "NGAS differs from the run that wrote the checkpoint"
        k = state["k_done"]
        diag = load_diagnostics((k * dt_check).value_in(units.yr))
        print(f"RESTART: check {k}/{n_checks_total}, t = {(k * dt_check).value_in(units.yr):.2f} yr", flush=True)
    else:
        k = 0
        state = dict(k_done=0, n_saved=0, next_map_yr=0.0, drained_planet_MJ=0.0, Ngas=Ngas)
        diag = new_diag()
        bodies = build_system()
        with open(os.path.join(RUN_DIR, "params.json"), "w") as f:
            json.dump(dict(Ngas=Ngas, t_end_yr=t_end.value_in(units.yr), dt_yr=dt.value_in(units.yr),
                           steps_per_inner_orbit=steps_per_inner_orbit, Rin=Rin, Rout=Rout,
                           Mdisk_MSun=Mdisk.value_in(units.MSun), Mplanet_MJ=Mplanet.value_in(units.MJupiter),
                           a_planet_au=a_au, r_hill_au=r_hill_au, alpha_bc=alpha_bc, buffer_width=buffer_width,
                           r_acc_planet_au=r_acc_planet_au, softening_planet_au=softening_planet_au,
                           flow_bin=flow_bin, planet_accretes=planet_accretes,
                           accretion_start_orbits=accretion_start_orbits,
                           tau_relax_orbits=tau_relax_orbits), f, indent=1)
        hr_measured = disk_state(bodies)["hr_z"]
        print(f"measured h/r = {hr_measured:.3f} (target {hr0}), estimated SPH h/H = "
              f"{sph_h_over_H(Ngas, Rin, Rout, hr_measured):.2f}", flush=True)
        plot_system(bodies, os.path.join(PLOT_DIR, "system_t0.png"), "t = 0")
    t_offset = k * dt_check            # time already simulated: the codes below start from their own t = 0

    # --- codes
    gravity = Huayno(converter)
    gravity.parameters.epsilon_squared = softening_planet ** 2     # softening of the planet seen by the gas
    gravity.particles.add_particles(bodies[bodies.name != "gas"])

    hydro = Fi(converter, mode="openmp")                            # parallelised with OMP_NUM_THREADS threads
    hydro.parameters.use_hydro_flag = True
    hydro.parameters.radiation_flag = False
    hydro.parameters.self_gravity_flag = False                     # self-gravity of the gas
    hydro.parameters.gamma = 1.0
    hydro.parameters.isothermal_flag = True
    hydro.parameters.integrate_entropy_flag = False
    hydro.parameters.timestep = dt
    hydro.parameters.artificial_viscosity_alpha = alpha_av
    hydro.parameters.beta = beta_av
    hydro.gas_particles.add_particles(bodies[bodies.name == "gas"])

    coupled = bridge.Bridge(use_threading=False)
    coupled.add_system(gravity, ())             # star and planet do not feel the gas
    coupled.add_system(hydro, (gravity,))       # but the gas feels them
    coupled.timestep = dt

    print(f"dt_bridge = T_planet / {round(Pplanet.value_in(units.yr) / dt.value_in(units.yr))} "
          f"(dt = {dt.value_in(units.yr):.4f} yr), {n_checks_total} drain/boundary checks to reach "
          f"{t_end.value_in(units.yr):.0f} yr", flush=True)

    def snapshot(k):
        """Copy the state of the codes to `bodies`, record the diagnostics, save maps and checkpoint."""
        sync = ["x", "y", "z", "vx", "vy", "vz"]
        gravity.particles.new_channel_to(bodies).copy_attributes(sync + ["mass"])    # mass: the sinks change it
        hydro.gas_particles.new_channel_to(bodies).copy_attributes(sync)
        snap = record(diag, bodies, k * dt_check,
                      gravity.particles[1].mass.value_in(units.MJupiter),
                      gravity.particles[0].mass.value_in(units.MSun),
                      state["drained_planet_MJ"])
        print(f"   planet mass = {diag['m_planet'][-1]:.4f} M_J | drained = {state['drained_planet_MJ']:.5f} M_J | "
              f"gas particles = {len(hydro.gas_particles)} | wall = {(time.time() - JOB_START) / 60:.1f} min", flush=True)
        if snap["t"] >= state["next_map_yr"] - 1e-6:
            tag = time_tag(snap["t"])
            np.savez_compressed(os.path.join(SNAP_DIR, f"gas_{tag}.npz"), t=snap["t"],
                                gas=snap["gas"].astype(np.float32), planet=snap["planet"])
            plot_sigma_map(snap, os.path.join(PLOT_DIR, f"sigma_map_{tag}.png"))
            plot_meridional_flow(diag, os.path.join(PLOT_DIR, f"meridional_flow_{tag}.png"))
            state["next_map_yr"] += map_every_yr
        state["k_done"] = k
        save_diagnostics(diag)
        save_checkpoint(bodies, state)

    if not restart:
        snapshot(0)

    # --- run
    finished = True
    try:
        while k < n_checks_total:
            k += 1
            coupled.evolve_model(k * dt_check - t_offset)

            # the sink (and so the accretion) is active only from accretion_start_orbits planet orbits on
            if k >= k_accretion_start:
                if k == k_accretion_start:
                    print(f"Sink and accretion switched on at t = {(k * dt_check).value_in(units.yr):.1f} yr "
                          f"({accretion_start_orbits} planet orbits)", flush=True)
                drained = drain_bound_gas(hydro.gas_particles, gravity.particles[1])   # bound gas leaves Fi
                if len(drained) > 0:
                    bodies.remove_particles(drained)                     # keep the local copy consistent
                    state["drained_planet_MJ"] += drained.mass.sum().value_in(units.MJupiter)
                    if planet_accretes:
                        add_to_planet(gravity.particles[1], drained)     # mass and momentum go to the planet

            # fixed Sigma at the disk edges, v_R and v_phi relaxed to the boundary values over a local orbit
            apply_boundaries(hydro, bodies, gravity.particles[0], dt_check.value_in(units.yr))

            if k % checks_per_snap == 0 or k == n_checks_total:
                snapshot(k)
                if k < n_checks_total and time.time() - JOB_START > WALL_BUDGET_S:
                    print("Wall-time budget used: checkpoint saved, run the same command again to continue.", flush=True)
                    finished = False
                    break
    finally:
        hydro.stop()
        gravity.stop()

    # --- plots and end of the run
    make_plots(bodies, diag, make_snapshot(bodies, k * dt_check))
    if finished:
        with open(os.path.join(RUN_DIR, "DONE"), "w") as f:
            f.write(f"finished at t = {(k * dt_check).value_in(units.yr):.2f} yr\n")
        print("Run finished.", flush=True)


if __name__ == "__main__":
    main()
