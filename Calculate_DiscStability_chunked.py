import os
import sys
import argparse
import resource
import warnings
from   collections                  import defaultdict
from   concurrent.futures           import ProcessPoolExecutor, as_completed
import numpy                        as     np
import h5py                         as     h5
from   scipy.spatial                import cKDTree
try:                                       # not needed for the per-galaxy measurement (local tests with h5py)
    import unyt
    import swiftsimio               as     sw
except ImportError:
    unyt = sw = None
warnings.filterwarnings("ignore", category=RuntimeWarning, append=1)

# --------------------------------------------------------------------------
# Disc-stability properties of every galaxy, following the definitions of Frosst, Obreschkow & Ludlow (2026, MNRAS 547,
# stag363; F26), which calibrate the exponential bar growth time tau_bar/t_orb of isolated discs in live haloes against
#   * f_disc  = M_disc(r < 2.2 Rd) / M_tot(r < 2.2 Rd)                       (F26 eq. 10; Fujii+18, Bland-Hawthorn+23)
#   * t_OP    = T_mean / |W| of all the matter within r < 2.2 Rd            (Ostriker & Peebles 1973; see below)
#   * eps_ELN = V_max / sqrt(G M_disc / Rd)                                  (F26 eq. 9; Efstathiou, Lake & Negroponte 1982)
#   * sigz_tilde = sigma_z / <v_phi> at Rd (bin Rd +/- 0.1 Rd), and t_orb = 2 pi Rd / <v_phi>(Rd)     (F26 eq. 14)
# with tau_bar/t_orb = 0.21 f_disc^-4 (eq. 11) and 0.13 f_disc^-4 / (1 - sigz_tilde/0.72) (eq. 14); both are stored in Gyr.
#
# Only STARS and GAS are read (no dark matter, no black holes). What would otherwise need the dark matter:
#   * V_max: SOAP's BoundSubhalo/MaximumCircularVelocity (all bound particles, DM included) is read directly.
#   * the circular-velocity curve V_c(R): from the GRAVITATIONAL POTENTIALS stored for star and gas particles,
#     V_c^2(R) = dPhi/dlnR, with Phi the median potential of star and gas particles in the disc midplane
#     (|z| < max(Z_MID_KPC, Z_MID_FRAC R)) in each radial bin. Phi is the total potential (all matter), so V_c includes the
#     dark matter. Tested on L012_m6 z = 0 (14 galaxies with >= 5000 star particles): the median V_c(pot)/V_c(enclosed
#     mass, all particles) over 0.5-5 r50 is 0.94-1.03 (median 1.01), and SOAP's V_max equals the peak of the
#     enclosed-mass curve.
#     SNIPSHOTS store no gas potentials: there Phi_mid is the median over the midplane STARS alone (the potential is a
#     property of the field, not of the tracer, so this only thins the bins). Tested on L012_m6 z = 0 (14 galaxies, gas
#     0-60 per cent of the midplane tracers): stars-only / stars+gas medians 1.000 for Vc_pot(2.2 Rd), f_disc, t_OP and
#     Q_Rd, 16-84th percentiles within 1.5 per cent, worst single galaxy 6 per cent (t_OP, Q_Rd). Detected from the file
#     (PartType0/Potentials); --stars-only-potential forces it on a snapshot, to test the difference. Header attribute
#     PotentialTracers records which was used.
#   * M_tot(r < 2.2 Rd) = 2.2 Rd V_c(2.2 Rd)^2 / G, the spherical (Keplerian) form, as Fujii+18 and Bland-Hawthorn+23
#     define f_disc = (V_disc / V_c)^2 at 2.2 Rd.
# The maximum mean stellar rotation velocity is also stored (vphi_stars_max), but it is NOT a good proxy for V_max:
# asymmetric drift (and bar streaming) puts it 9-20 per cent below V_c even in discs with D/T > 0.8 on L012_m6, more in
# hotter discs, and disc temperature correlates with the presence of a bar.
#
# Disc mass, counted as SOAP's D/T (twice the counter-rotating stellar mass is bulge): M_disc(<X) = M*(<X) - 2 M*(<X,
# v_phi < 0). Rd (fiducial, as F26): the face-on radius enclosing 26.4 per cent of the disc mass in the sphere.
# Variants: Rd_264 (26.4 per cent of all stars), Rd_exp (exponential fit to Sigma over R_FIT_LO-R_FIT_HI r50),
# Rd_R50 = R50_2D / 1.678 and Rd_r50 = r50 / 1.678. eps_ELN uses M_disc = D/T * M* (SOAP 50 kpc, as the bar catalogues).
# Also stored: the kinematic disc mass (stars with v_phi / V_c(R) > CIRC_MIN), the cold gas (T < T_COLD) and SOAP HI + H2.
#
# Differences from F26's isolated, bulgeless, gas-free discs: t_OP and the kinematics at Rd use all stars (a bulge adds
# random motion and lowers <v_phi>, so sigz_tilde_Vc and t_orb_Vc, normalised by V_c(Rd), are stored as well); the
# eps_ELN disc mass excludes gas (variant eps_ELN_coldgas includes HI + H2).
#
# t_OP follows OP73: T_mean (kinetic energy of the mean rotation of stars, cold and hot gas; DM taken as non-rotating)
# over |W| (potential energy of all the mass, from M(r) = r V_c^2 / G), both within a sphere of 2.2 Rd (also k r50).
# F26 eq. 8 (T / |2 Pi + 2 T| of the stars alone) leaves the halo out of |W| and is kept only as t_OP_F26.
# Also stored: the stellar Toomre Q (Q_Rd, Q_min over 0.5-3 Rd).
#
# Frame (as Calculate_VdispStars_rhalf.py / Calculate_Bar_Prof.py): centre input_halos.halo_centre, velocities relative
# to the exclusive_sphere_50kpc stellar centre-of-mass velocity, z axis along the exclusive_sphere_50kpc stellar angular
# momentum. All star and gas particles in the sphere of R_SPH_FAC * r50 are used (bound or not), as the Central and fDM
# catalogues.
#
# Profiles (HaloData/prof_<name>, shape (N, N_RBIN)), in cylindrical radial bins RBIN_EDGES * r50 (Header):
#   Sigma_stars [Msun/kpc^2], vphi_stars, sigR_stars, sigphi_stars, sigz_stars, vphi_coldgas, Vc_pot [km/s],
#   Phi_mid [(km/s)^2], Q_stars, N_stars, N_mid.
#
# Cell-batched exactly as Calculate_Central_rhalf_chunked.py (home cells, pass 1 / pass 2, box-edge galaxies skipped,
# --chunk-id / --n-chunks). Combine the chunks with merge_DiscStability_chunks.py.
#
# Usage:  python Calculate_DiscStability_chunked.py --box L200_m6 --snap 127 --chunk-id 0 --n-chunks 8
# --------------------------------------------------------------------------

# --- Local test path ---
#BasePath     = "/Users/matthewfrosst/Documents/COLIBRE/" ; SnapBase = "colibre_"
#BoxDir       = ["L012_m6/"]                         ; RunDir   = "THERMAL_AGN_m6/" ; snap = 127
#OutBase      = "/Users/matthewfrosst/Documents/COLIBRE/Frosst_2026_Outputs/"

# --- COSMA paths ---
BasePath     = "/cosma8/data/dp004/colibre/Runs/"   ; SnapBase = "colibre_"
OutBase      = "/cosma8/data/do019/dc-fros1/Frosst_2026_Outputs/"
BoxDir       = ["L200_m6/"]                         ; RunDir   = "THERMAL_AGN_m6/" ; snap = 127

fname        = "DiscStability_"

# ---- analysis information ----
Nstar_min    = 5e3            # same selection as the bar, fDM and Central catalogues
Nstar_max    = 1e10
G_KPC        = 4.30091e-6     # G [kpc (km/s)^2 / Msun]
R_SPH_FAC    = 5.0            # particles read within R_SPH_FAC * r50 of the centre
N_RBIN       = 24
RBIN_EDGES   = np.geomspace(0.1, R_SPH_FAC, N_RBIN + 1)     # cylindrical radial bins [r50]
NMIN_BIN     = 20             # particles per bin for a profile value
Z_MID_KPC    = 0.3            # midplane slab for the potential: |z| < max(Z_MID_KPC, Z_MID_FRAC * R)
Z_MID_FRAC   = 0.1
VMAX_RANGE   = (0.5, R_SPH_FAC)   # [r50] range searched for the maxima of V_c(pot) and <v_phi>
R_FIT_LO, R_FIT_HI = 1.0, 3.0     # [r50] exponential fit range for R_d
CIRC_MIN     = 0.7            # kinematic disc: j_z / (R V_c(R)) > CIRC_MIN
T_COLD       = 10**4.5        # [K] cold gas (the rotating gas disc), as the Central catalogue
OP_APERTURES = [1, 2, 3, 4]   # [r50] extra spheres for OP73 t (<= the last radial-bin centre, ~4.6 r50)
EXP_RD       = 1.678          # R_50(2D) / R_d for an exponential disc
COARSE       = 4              # wider bins (in fine bins) for sparse components in OP73's T_mean
FRAC_RD      = 0.264          # face-on mass fraction inside R_d for an exponential disc (Frosst+2026)
KPC_PER_KMS_GYR = 0.977792   # 1 kpc / (1 km/s) in Gyr

N_WORKERS    = int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 1))

SCALARS = ['Vc_pot_max', 'R_Vc_pot_max', 'vphi_stars_max', 'R_vphi_stars_max', 'vphi_coldgas_max',
           'Rd', 'Rd_264', 'Rd_exp', 'Rd_R50', 'R50_2D', 'Vc_pot_Rd', 'Vc_pot_2p2Rd',
           'Mstar_sph', 'Mkin_disc_sph', 'Mcoldgas_sph',
           'Mstar_2p2Rd', 'Mdisc_2p2Rd', 'Mcoldgas_2p2Rd', 'Mtot_2p2Rd', 'f_disc', 'f_disc_stars', 'f_disc_coldgas',
           'vphi_Rd', 'sigz_Rd', 'sigR_Rd', 'sigz_tilde', 'sigz_tilde_Vc', 't_orb', 't_orb_Vc', 'Q_Rd', 'Q_min',
           't_OP', 't_OP_F26'] + \
          [f'{q}_{k}' for k in ['2p2Rd'] + [f'{a:g}r50' for a in OP_APERTURES]
           for q in ('Tmean', 'Tmean_stars', 'W', 't_OP')]
PROFILES = ['Sigma_stars', 'vphi_stars', 'sigR_stars', 'sigphi_stars', 'sigz_stars', 'vphi_coldgas', 'Vc_pot', 'Phi_mid',
            'Q_stars', 'N_stars', 'N_mid']


# --------------------------------------------------------------------------
# ---- frame, profiles and per-galaxy measurement (numpy only) ----
def rotation_matrix_from_vectors(vec1, vec2):
    # as colibre_utility.rotation_matrix_from_vectors (copied so the measurement needs no other module)
    a, b = (vec1 / np.linalg.norm(vec1)).reshape(3), (vec2 / np.linalg.norm(vec2)).reshape(3)
    v = np.cross(a, b) ; c = np.dot(a, b) ; s = np.linalg.norm(v)
    if s < 1e-12:
        return np.eye(3) if c > 0 else np.diag([1.0, -1.0, -1.0])
    kmat = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + kmat + kmat.dot(kmat) * ((1 - c) / (s ** 2))

def cylindrical(x, v):
    # disc-frame positions/velocities -> R, z, v_R, v_phi, v_z
    R = np.hypot(x[:, 0], x[:, 1])
    Rs = np.maximum(R, 1e-8)
    vR = (x[:, 0] * v[:, 0] + x[:, 1] * v[:, 1]) / Rs
    vphi = (x[:, 0] * v[:, 1] - x[:, 1] * v[:, 0]) / Rs
    return R, x[:, 2], vR, vphi, v[:, 2]

def binned_mean(ib, m, q, nb):
    # mass-weighted mean and dispersion of q in each bin (ib = bin index, -1 outside), and counts
    ok = ib >= 0
    M  = np.bincount(ib[ok], weights=m[ok], minlength=nb)
    N  = np.bincount(ib[ok], minlength=nb)
    with np.errstate(invalid='ignore', divide='ignore'):
        mu  = np.bincount(ib[ok], weights=m[ok] * q[ok], minlength=nb) / M
        var = np.bincount(ib[ok], weights=m[ok] * q[ok]**2, minlength=nb) / M - mu**2
    mu[N < NMIN_BIN] = np.nan ; var[N < NMIN_BIN] = np.nan
    return mu, np.sqrt(np.clip(var, 0, None)), M, N

def fill_finite(x, y):
    # linear interpolation over NaN gaps (no extrapolation)
    ok = np.isfinite(y)
    if ok.sum() < 2:
        return y
    out = y.copy()
    inner = (x >= x[ok][0]) & (x <= x[ok][-1])
    out[inner] = np.interp(x[inner], x[ok], y[ok])
    return out

def streaming(R, ib, m, v, msk, edges):
    """Mean rotation <v_phi> of the particles in msk, per particle: from its cylindrical radial bin; where that bin has
    fewer than NMIN_BIN particles (or R is outside the bins), from bins COARSE times wider; then from all of them."""
    out = np.full(len(m), np.nan)
    if msk.sum() == 0:
        return np.zeros(len(m))
    fine, _, _, _ = binned_mean(np.where(msk, ib, -1), m, v, N_RBIN)
    ok = msk & (ib >= 0)
    out[ok] = fine[ib[ok]]
    ce = edges[::COARSE] if (N_RBIN % COARSE == 0) else np.append(edges[::COARSE], edges[-1])
    ic = np.searchsorted(ce, R, side='right') - 1
    ic[(ic < 0) | (ic >= len(ce) - 1)] = -1
    coarse, _, _, _ = binned_mean(np.where(msk, ic, -1), m, v, len(ce) - 1)
    gap = msk & ~np.isfinite(out) & (ic >= 0)
    out[gap] = coarse[ic[gap]]
    gap = msk & ~np.isfinite(out)
    out[gap] = np.average(v[msk], weights=m[msk]) if msk.sum() >= NMIN_BIN else 0.0
    out[~msk] = 0.0
    return out

def measure_galaxy(stars, gas, r50, vcom, angJ):
    """stars / gas: dicts of numpy arrays for the particles within R_SPH_FAC * r50 of the centre, positions relative to
    it [kpc, physical]: x (N,3), v (N,3) [km/s, peculiar], m [Msun], phi [(km/s)^2, physical]; gas also T [K].
    Returns (scalars dict, profiles dict)."""
    S = {k: np.nan for k in SCALARS}
    P = {k: np.full(N_RBIN, np.nan) for k in PROFILES}
    if len(stars['m']) < NMIN_BIN or not np.all(np.isfinite(angJ)) or np.linalg.norm(angJ) == 0:
        return S, P
    Rot = rotation_matrix_from_vectors(np.asarray(angJ, float), [0.0, 0.0, 1.0])
    edges = RBIN_EDGES * r50
    Rc = np.sqrt(edges[1:] * edges[:-1])
    lnRc = np.log(Rc)

    def frame(p):
        x = p['x'] @ Rot.T ; v = (p['v'] - vcom) @ Rot.T
        R, z, vR, vphi, vz = cylindrical(x, v)
        ib = np.searchsorted(edges, R, side='right') - 1
        ib[(ib < 0) | (ib >= N_RBIN)] = -1
        return x, R, z, vR, vphi, vz, ib, np.linalg.norm(x, axis=1)

    xs, Rs, zs, vRs, vphis, vzs, ibs, rs = frame(stars)
    ms = stars['m']
    cold = gas['T'] < T_COLD if len(gas['m']) else np.zeros(0, bool)
    if len(gas['m']):
        xg, Rg, zg, vRg, vphig, vzg, ibg, rg = frame(gas)
    else:
        Rg = zg = vphig = rg = np.zeros(0) ; ibg = np.zeros(0, int)

    # --- stellar profiles
    vphi_s, sphi_s, Mbin, Nbin = binned_mean(ibs, ms, vphis, N_RBIN)
    _, sR_s, _, _ = binned_mean(ibs, ms, vRs, N_RBIN)
    _, sz_s, _, _ = binned_mean(ibs, ms, vzs, N_RBIN)
    area = np.pi * (edges[1:]**2 - edges[:-1]**2)
    Sig = Mbin / area ; Sig[Nbin < NMIN_BIN] = np.nan
    P.update(Sigma_stars=Sig, vphi_stars=vphi_s, sigR_stars=sR_s, sigphi_stars=sphi_s, sigz_stars=sz_s,
             N_stars=Nbin.astype(float))
    if cold.any():
        vphi_g, _, _, _ = binned_mean(np.where(cold, ibg, -1), gas['m'], vphig, N_RBIN)
        P['vphi_coldgas'] = vphi_g
    else:
        vphi_g = np.full(N_RBIN, np.nan)

    # --- circular velocity from the midplane potential (stars + gas)
    Rall = np.concatenate([Rs, Rg]) ; zall = np.concatenate([zs, zg])
    phall = np.concatenate([stars['phi'], gas['phi'] if len(gas['m']) else np.zeros(0)])
    iball = np.concatenate([ibs, ibg])
    mid = (np.abs(zall) < np.maximum(Z_MID_KPC, Z_MID_FRAC * Rall)) & (iball >= 0) & np.isfinite(phall)
    Nmid = np.bincount(iball[mid], minlength=N_RBIN)
    phm = np.full(N_RBIN, np.nan)
    for j in np.where(Nmid >= NMIN_BIN)[0]:
        phm[j] = np.median(phall[mid][iball[mid] == j])
    P['Phi_mid'] = phm ; P['N_mid'] = Nmid.astype(float)
    ok = np.isfinite(phm)
    vc2 = np.full(N_RBIN, np.nan)
    if ok.sum() >= 3:
        d = np.gradient(phm[ok], lnRc[ok])                      # dPhi/dlnR on the finite bins
        d = np.convolve(np.pad(d, 1, mode='edge'), np.ones(3) / 3, mode='valid')   # 3-bin running mean
        vc2[ok] = d
    Vc = np.sqrt(np.clip(vc2, 0, None)) ; Vc[~np.isfinite(vc2)] = np.nan
    P['Vc_pot'] = Vc

    # --- maxima within VMAX_RANGE
    rng = (Rc >= VMAX_RANGE[0] * r50) & (Rc <= VMAX_RANGE[1] * r50)
    for prof, kv, kr in ((Vc, 'Vc_pot_max', 'R_Vc_pot_max'), (vphi_s, 'vphi_stars_max', 'R_vphi_stars_max'),
                         (vphi_g, 'vphi_coldgas_max', None)):
        sel = rng & np.isfinite(prof)
        if sel.any():
            j = np.where(sel)[0][np.argmax(prof[sel])]
            S[kv] = prof[j]
            if kr:
                S[kr] = Rc[j]

    # --- disc scale length
    #  Rd (fiducial, Frosst+2026 sec. 2.1): face-on radius enclosing 26.4 per cent of the DISC mass, with the disc mass
    #  profile counted as SOAP's D/T is, M_disc(<R) = M*(<R) - 2 M*(<R, v_phi < 0) (a bulge has as much mass counter- as
    #  co-rotating). Rd_264: the same for all stars. Rd_exp: exponential fit to Sigma over R_FIT_LO-R_FIT_HI r50.
    fit = (Rc >= R_FIT_LO * r50) & (Rc <= R_FIT_HI * r50) & np.isfinite(Sig) & (Sig > 0)
    if fit.sum() >= 3:
        slope = np.polyfit(Rc[fit], np.log(Sig[fit]), 1, w=np.sqrt(Nbin[fit]))[0]
        S['Rd_exp'] = -1.0 / slope if slope < 0 else np.nan
    o = np.argsort(Rs) ; Ro = Rs[o] ; cm = np.cumsum(ms[o])
    S['R50_2D'] = np.interp(0.5 * cm[-1], cm, Ro)              # face-on, stars in the sphere
    S['Rd_R50'] = S['R50_2D'] / EXP_RD
    S['Rd_264'] = np.interp(FRAC_RD * cm[-1], cm, Ro)
    md = np.maximum.accumulate(np.clip(cm - 2 * np.cumsum((ms * (vphis < 0))[o]), 0, None))
    if md[-1] > 0:
        S['Rd'] = np.interp(FRAC_RD * md[-1], md, Ro)

    # --- masses in the sphere: all stars, kinematic disc (j_z / (R V_c(R)) > CIRC_MIN), cold gas
    S['Mstar_sph'] = ms.sum()
    Vcf = fill_finite(lnRc, Vc) ; fin = np.isfinite(Vcf)
    if fin.sum() >= 2:
        vc_at = np.interp(np.log(np.maximum(Rs, edges[0])), lnRc[fin], Vcf[fin])
        S['Mkin_disc_sph'] = ms[vphis > CIRC_MIN * vc_at].sum()   # j_z/(R V_c) = v_phi / V_c
    S['Mcoldgas_sph'] = gas['m'][cold].sum() if cold.any() else 0.0

    # per-particle local mean rotation (the stellar <v_phi> of its radial bin; global mean where a bin is too sparse)
    vloc = np.where(ibs >= 0, vphi_s[np.clip(ibs, 0, None)], np.nan)
    vloc[~np.isfinite(vloc)] = np.average(vphis, weights=ms)

    Rd = S['Rd']
    if np.isfinite(Rd) and fin.sum() >= 2:
        Vc_at = lambda R: float(np.interp(np.log(R), lnRc[fin], Vcf[fin], left=np.nan, right=np.nan))
        R22 = 2.2 * Rd
        S['Vc_pot_Rd'], S['Vc_pot_2p2Rd'] = Vc_at(Rd), Vc_at(R22)

        # f_disc (Frosst+2026 eq. 10; F18, BH23) in a sphere of 2.2 Rd. M_tot(<2.2 Rd) = 2.2 Rd V_c(2.2 Rd)^2 / G (the
        # spherical/Keplerian form, as F18 and BH23 define f_disc = (V_disc/V_c)^2), so no dark matter is read.
        in_s = rs <= R22
        S['Mstar_2p2Rd'] = ms[in_s].sum()
        S['Mdisc_2p2Rd'] = max(S['Mstar_2p2Rd'] - 2 * ms[in_s & (vphis < 0)].sum(), 0.0)
        S['Mcoldgas_2p2Rd'] = gas['m'][(rg <= R22) & cold].sum() if cold.any() else 0.0
        S['Mtot_2p2Rd'] = R22 * S['Vc_pot_2p2Rd']**2 / G_KPC
        S['f_disc'] = S['Mdisc_2p2Rd'] / S['Mtot_2p2Rd']
        S['f_disc_stars'] = S['Mstar_2p2Rd'] / S['Mtot_2p2Rd']
        S['f_disc_coldgas'] = (S['Mdisc_2p2Rd'] + S['Mcoldgas_2p2Rd']) / S['Mtot_2p2Rd']

        # kinematics at Rd (Frosst+2026: cylindrical bin Rd +/- 0.1 Rd): t_orb = 2 pi Rd / <v_phi>(Rd), sigma_z/<v_phi>
        ann = np.abs(Rs - Rd) <= 0.1 * Rd
        if ann.sum() >= NMIN_BIN:
            w = ms[ann] ; vp = np.average(vphis[ann], weights=w)
            S['vphi_Rd'] = vp
            S['sigz_Rd'] = np.sqrt(np.average((vzs[ann] - np.average(vzs[ann], weights=w))**2, weights=w))
            S['sigR_Rd'] = np.sqrt(np.average((vRs[ann] - np.average(vRs[ann], weights=w))**2, weights=w))
            S['sigz_tilde'] = S['sigz_Rd'] / vp
            S['t_orb'] = 2 * np.pi * Rd / vp * KPC_PER_KMS_GYR if vp > 0 else np.nan
            # bulge stars in the annulus lower <v_phi>(Rd); the V_c-normalised versions are insensitive to that
            if np.isfinite(S['Vc_pot_Rd']) and S['Vc_pot_Rd'] > 0:
                S['sigz_tilde_Vc'] = S['sigz_Rd'] / S['Vc_pot_Rd']
                S['t_orb_Vc'] = 2 * np.pi * Rd / S['Vc_pot_Rd'] * KPC_PER_KMS_GYR

        # Toomre Q of the stars, Q = sigma_R kappa / (3.36 G Sigma), kappa^2 = 2 (V_c/R)^2 (1 + dlnV_c/dlnR)
        Q = np.full(N_RBIN, np.nan)
        if fin.sum() >= 3:
            dlnV = np.full(N_RBIN, np.nan) ; dlnV[fin] = np.gradient(np.log(Vcf[fin]), lnRc[fin])
            kap = np.sqrt(np.clip(2 * (Vcf / Rc)**2 * (1 + dlnV), 0, None))
            Q = sR_s * kap / (3.36 * G_KPC * Sig)
        P['Q_stars'] = Q
        sel = np.isfinite(Q) & (Rc >= 0.5 * Rd) & (Rc <= 3 * Rd)
        if sel.any():
            S['Q_min'] = Q[sel].min()
        okQ = np.isfinite(Q)
        if okQ.sum() >= 2:
            S['Q_Rd'] = float(np.interp(np.log(Rd), lnRc[okQ], Q[okQ], left=np.nan, right=np.nan))

        # F26 eq. 8 form, T / |2 Pi + 2 T| of the stars within R <= 2.2 Rd (T = 1/2 <v_phi>^2, Pi = 1/2 [<(v_phi -
        # <v_phi>)^2> + <v_R^2> + <v_z^2>]). Kept only for comparison with F26: it uses the virial theorem with the
        # stars' kinetic energy alone, so it leaves out the halo's share of |W| and is not OP73's t.
        c22 = Rs <= R22
        if c22.sum() >= NMIN_BIN:
            w = ms[c22] ; avg = lambda q: np.average(q, weights=w)
            mphi = avg(vphis[c22])
            T, Pi = 0.5 * mphi**2, 0.5 * (avg((vphis[c22] - mphi)**2) + avg(vRs[c22]**2) + avg(vzs[c22]**2))
            S['t_OP_F26'] = T / (2 * Pi + 2 * T)

    # --- Ostriker & Peebles (1973): t = T_mean / |W| for ALL the matter in a sphere of radius R_ap.
    #   T_mean: kinetic energy of the mean (rotational) motion, 1/2 sum m <v_phi>^2, with <v_phi> the mass-weighted mean
    #     rotation of each component in each cylindrical radial bin (stars, cold gas, hot gas separately; random motions
    #     excluded). Dark matter is not read and is taken to have no net rotation (as OP73's halo). Where a bin has fewer
    #     than NMIN_BIN particles of a component (often the case for hot gas), its mean comes from bins 4 times wider,
    #     then from all of that component in the sphere (see streaming()).
    #   W: gravitational potential energy of all the mass (DM included) inside R_ap, spherical:
    #     W = -int_0^R_ap G M(r) dM / r = -int_0^R_ap V_c^2 dM,  M(r) = r V_c(r)^2 / G from the potential V_c.
    #   t depends on R_ap (|W| grows with the halo faster than T_mean), so it is stored at 2.2 Rd (fiducial, the radius
    #   of f_disc) and at k r50 (OP_APERTURES).
    if fin.sum() >= 3:
        r_, V2 = Rc[fin], Vcf[fin]**2
        Mr = np.maximum.accumulate(r_ * V2 / G_KPC)                # spherical M(<r) from V_c, kept monotonic
        comps = [(ms, rs, streaming(Rs, ibs, ms, vphis, np.ones(len(ms), bool), edges))]
        if len(gas['m']):
            for msk in (cold, ~cold):
                if msk.any():
                    comps.append((gas['m'][msk], rg[msk], streaming(Rg, ibg, gas['m'], vphig, msk, edges)[msk]))

        def op73(R_ap):
            if not (r_[0] <= R_ap <= r_[-1] * 1.0001):
                return np.nan, np.nan, np.nan
            Ts = 0.5 * np.sum(ms[rs < R_ap] * comps[0][2][rs < R_ap]**2)
            T = sum(0.5 * np.sum(m[r < R_ap] * v[r < R_ap]**2) for m, r, v in comps)
            VV = np.append(V2[r_ < R_ap], np.interp(R_ap, r_, V2))
            MM = np.append(Mr[r_ < R_ap], np.interp(R_ap, r_, Mr))
            W = 0.6 * MM[0] * VV[0] + np.sum(0.5 * (VV[1:] + VV[:-1]) * np.diff(MM))   # uniform sphere inside r_[0]
            return T, Ts, W

        aps = [('2p2Rd', 2.2 * S['Rd'])] if np.isfinite(S['Rd']) else []
        aps += [(f'{k:g}r50', k * r50) for k in OP_APERTURES]
        for lab, R_ap in aps:
            T, Ts, W = op73(R_ap)
            S[f'Tmean_{lab}'], S[f'Tmean_stars_{lab}'], S[f'W_{lab}'] = T, Ts, W
            S[f't_OP_{lab}'] = T / W if W > 0 else np.nan
        S['t_OP'] = S['t_OP_2p2Rd']
    return S, P


# --------------------------------------------------------------------------
# ---- SOAP reads and cell-batched particle reads (as Calculate_Central_rhalf_chunked.py) ----
def free_column(group, name):
    try:
        delattr(group, name)
    except AttributeError:
        setattr(group, '_' + name, None)

def read_selected(group, name, idx):
    full = getattr(group, name)
    sel  = full[idx]
    del full
    free_column(group, name)
    return sel

def peak_mem_gb():
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / 1e9 if sys.platform == 'darwin' else peak / 1e6

def phys(x, unit):
    x.convert_to_physical()
    return np.asarray(x.to_value(unit), dtype=float)

def has_gas_potentials(Swiftfile):
    # snapshots store PartType0/Potentials, snipshots do not (star potentials are in both)
    with h5.File(Swiftfile, 'r') as f:
        if 'Potentials' not in f['PartType4']:
            raise KeyError(f'{Swiftfile}: no star potentials (PartType4/Potentials); V_c cannot be measured')
        return 'Potentials' in f['PartType0']

def load_region(Swiftfile, lo_comov, hi_comov, gas_pot=True):
    region = [[lo_comov[k], hi_comov[k]] * unyt.kpc for k in range(3)]
    try:
        mask = sw.mask(Swiftfile, spatial_only=True, safe_padding=False)
    except TypeError:
        mask = sw.mask(Swiftfile, spatial_only=True)
    mask.constrain_spatial(region)
    data = sw.load(Swiftfile, mask=mask)
    parts = {}
    for p in ('stars', 'gas'):
        g = getattr(data, p)
        d = dict(x=phys(g.coordinates, 'kpc'), v=phys(g.velocities, 'km/s'), m=phys(g.masses, 'Msun'))
        if p == 'stars' or gas_pot:
            d['phi'] = phys(g.potentials, 'km**2/s**2')
        else:                       # NaN: measure_galaxy drops non-finite potentials from the midplane median
            d['phi'] = np.full(len(d['m']), np.nan)
        if p == 'gas':
            d['T'] = phys(g.temperatures, 'K')
        parts[p] = d
    return parts

def subset(p, idx, c):
    out = {k: v[idx] for k, v in p.items()}
    out['x'] = out['x'] - c
    return out

def measure_particles(parts, halo_list):
    trees = {p: (cKDTree(parts[p]['x']) if len(parts[p]['m']) else None) for p in parts}
    results = []
    for (local_i, c, r50, vcom, angJ) in halo_list:
        sub = {}
        for p in parts:
            idx = np.array(trees[p].query_ball_point(c, R_SPH_FAC * r50), dtype=int) if trees[p] is not None else np.zeros(0, int)
            sub[p] = subset(parts[p], idx, c)
        results.append((local_i,) + measure_galaxy(sub['stars'], sub['gas'], r50, vcom, angJ))
    return results

def measure_region(task):
    (Swiftfile, lo_comov, hi_comov, halo_list, gas_pot) = task
    parts = load_region(Swiftfile, lo_comov, hi_comov, gas_pot)
    n_loaded = sum(len(parts[p]['m']) for p in parts)
    return measure_particles(parts, halo_list), n_loaded, peak_mem_gb()

def assign_cells(centres_comov, r_comov, cell_size, n_cells, boxsize):
    idx   = np.floor(centres_comov / cell_size).astype(int) % n_cells
    local = centres_comov - idx * cell_size
    r     = r_comov[:, None]
    inside   = np.all((local - r >= 0.0) & (local + r <= cell_size), axis=1)
    box_edge = np.any((centres_comov - r < 0.0) | (centres_comov + r > boxsize), axis=1)
    flat  = (idx[:, 0] * n_cells + idx[:, 1]) * n_cells + idx[:, 2]
    return idx, flat, inside, box_edge

def eln(V, M, Rd):
    with np.errstate(invalid='ignore', divide='ignore'):
        return V / np.sqrt(G_KPC * M / Rd)


# --------------------------------------------------------------------------
if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument("--snap", type=int, default=snap)
    parser.add_argument("--chunk-id", type=int, default=0)
    parser.add_argument("--n-chunks", type=int, default=1)
    parser.add_argument("--box",  type=str, default=None, help=f"volume and resolution, e.g. L025_m7 (default: {BoxDir[0].rstrip('/')})")
    parser.add_argument("--run",  type=str, default=None, help="run directory (default: THERMAL_AGN_<resolution of --box>)")
    parser.add_argument("--stars-only-potential", action="store_true",
                        help="V_c from the star potentials only, even if gas potentials exist (snipshot test on a snapshot)")
    args = parser.parse_args()
    if args.box is not None: BoxDir = [args.box.rstrip('/') + '/']
    if args.run is not None:
        RunDir = args.run.rstrip('/') + '/'
    elif args.box is not None:
        RunDir = 'THERMAL_AGN_' + BoxDir[0].rstrip('/').split('_')[-1] + '/'
    print(f'Run: {BoxDir[0]}{RunDir}  snapshot {args.snap}')
    snap = args.snap

    for Dir in BoxDir:
        ext4 = str(snap).zfill(4) ; ext3 = str(snap).zfill(3)
        Swiftfile = BasePath+Dir+RunDir+"snapshots/"+SnapBase+ext4+"/colibre_"+ext4+".hdf5"
        soap_file = BasePath+Dir+RunDir+"SOAP-HBT/halo_properties_"+ext4+".hdf5"

        gas_pot = has_gas_potentials(Swiftfile) and not args.stars_only_potential
        pot_tracers = 'stars+gas' if gas_pot else 'stars'
        print(f'Snapshot file: {Swiftfile}\n  V_c from the midplane potential of: {pot_tracers}')
        print('SOAP file: ', soap_file)
        soap = sw.load(soap_file)
        Nstar_subhalo = soap.bound_subhalo.number_of_star_particles
        lhalo = np.where((Nstar_subhalo >= Nstar_min) & (Nstar_subhalo <= Nstar_max))[0]
        del Nstar_subhalo ; free_column(soap.bound_subhalo, 'number_of_star_particles')
        n_gal = len(lhalo)
        print('  Number of galaxies selected: ', n_gal)

        def rd(group, name, unit=None):
            a = read_selected(group, name, lhalo)
            if unit is not None:
                a.convert_to_physical() ; a = a.to(unit)
            return np.asarray(a.value if hasattr(a, 'value') else a)
        r50        = rd(soap.bound_subhalo, 'half_mass_radius_stars', 'kpc')
        centres    = rd(soap.input_halos, 'halo_centre', 'kpc')
        is_central = rd(soap.input_halos, 'is_central')
        TrackId    = rd(soap.input_halos_hbtplus, 'track_id')
        vmax       = rd(soap.bound_subhalo, 'maximum_circular_velocity', 'km/s')
        def rd_opt(group, name, unit):                         # absent in some SOAP versions -> NaN
            try:
                return rd(group, name, unit)
            except (AttributeError, KeyError):
                return np.full(n_gal, np.nan)
        vmax_u     = rd_opt(soap.bound_subhalo, 'maximum_circular_velocity_unsoftened', 'km/s')
        r_vmax_u   = rd_opt(soap.bound_subhalo, 'maximum_circular_velocity_radius_unsoftened', 'kpc')
        ex = soap.exclusive_sphere_50kpc
        mstar      = rd(ex, 'stellar_mass', 'Msun')
        DT         = rd(ex, 'disc_to_total_stellar_mass_fraction')
        mHI        = rd(ex, 'atomic_hydrogen_mass', 'Msun')
        mH2        = rd(ex, 'molecular_hydrogen_mass', 'Msun')
        vcom       = rd(ex, 'stellar_centre_of_mass_velocity', 'km/s')
        angJ       = rd(ex, 'angular_momentum_stars')            # direction only
        print(f'  Peak memory after SOAP reads: {peak_mem_gb():.1f} GB')

        mask0       = sw.mask(Swiftfile, spatial_only=True)
        meta        = mask0.metadata
        ScaleFactor = float(meta.scale_factor)
        redshift    = 1.0/ScaleFactor - 1.0
        cell_size   = float(mask0.cell_size.to('kpc').value[0])
        box_comov   = meta.boxsize.copy() ; box_comov.convert_to_units('kpc')
        box_comov   = float(box_comov.value[0])
        n_cells     = int(round(box_comov / cell_size))
        print(f'  Cell size: {cell_size:.1f} comoving kpc ({n_cells}^3 cells); using {N_WORKERS} workers')

        c_comov = centres / ScaleFactor
        r_comov = R_SPH_FAC * r50 / ScaleFactor
        cell_idx, cell_flat, inside, box_edge = assign_cells(c_comov, r_comov, cell_size, n_cells, box_comov)
        in_chunk = (cell_flat % args.n_chunks) == args.chunk_id
        mine     = np.where(in_chunk)[0]
        pass1    = mine[inside[mine]]
        pass2    = mine[~inside[mine] & ~box_edge[mine]]
        skipped  = mine[~inside[mine] & box_edge[mine]]
        print(f'  chunk {args.chunk_id}/{args.n_chunks}: {len(mine)} galaxies ({len(pass1)} inside their home cell, '
              f'{len(pass2)} crossing a cell boundary, {len(skipped)} skipped at the box edge)')

        entry = lambda i: (i, centres[i], r50[i], vcom[i], angJ[i])
        cell_groups = defaultdict(list)
        for i in pass1:
            cell_groups[tuple(cell_idx[i])].append(entry(i))
        tasks = []
        for idx, halo_list in cell_groups.items():
            lo = np.array(idx) * cell_size
            tasks.append((Swiftfile, lo, lo + cell_size, halo_list, gas_pot))
        for i in pass2:
            tasks.append((Swiftfile, c_comov[i] - r_comov[i], c_comov[i] + r_comov[i], [entry(i)], gas_pot))
        tasks.sort(key=lambda t: -len(t[3]))
        print(f'  {len(cell_groups)} cell reads + {len(pass2)} single-galaxy reads')

        row_of = {g: k for k, g in enumerate(mine)}
        SC = {k: np.full(len(mine), np.nan) for k in SCALARS}
        PR = {k: np.full((len(mine), N_RBIN), np.nan) for k in PROFILES}
        max_loaded, max_rss, n_done = 0, 0.0, 0
        with ProcessPoolExecutor(max_workers=N_WORKERS) as pool:
            futures = [pool.submit(measure_region, t) for t in tasks]
            for it, fut in enumerate(as_completed(futures)):
                results, n_loaded, worker_rss = fut.result()
                for (i, s, p) in results:
                    for k in SCALARS: SC[k][row_of[i]] = s[k]
                    for k in PROFILES: PR[k][row_of[i]] = p[k]
                n_done += len(results)
                max_loaded = max(max_loaded, n_loaded) ; max_rss = max(max_rss, worker_rss)
                if (it + 1) % 200 == 0 or it + 1 == len(tasks):
                    print(f'  ... {it+1}/{len(tasks)} reads done, {n_done}/{len(pass1)+len(pass2)} galaxies '
                          f'(max particles in one read: {max_loaded}, max worker memory: {max_rss:.1f} GB)', flush=True)

        # --- ELN variants from the stored ingredients (others can be rebuilt in the post-analysis)
        Mdisc = DT[mine] * mstar[mine]
        Mcold = mHI[mine] + mH2[mine]
        ELN = {'eps_ELN':        eln(vmax[mine], Mdisc, SC['Rd']),               # fiducial: SOAP V_max, D/T M*, Rd (26.4%)
               'eps_ELN_Rdexp':  eln(vmax[mine], Mdisc, SC['Rd_exp']),
               'eps_ELN_Rdr50':  eln(vmax[mine], Mdisc, r50[mine] / EXP_RD),
               'eps_ELN_VcPot':  eln(SC['Vc_pot_max'], Mdisc, SC['Rd']),
               'eps_ELN_vphi':   eln(SC['vphi_stars_max'], Mdisc, SC['Rd']),
               'eps_ELN_coldgas': eln(vmax[mine], Mdisc + Mcold, SC['Rd'])}
        # predicted exponential bar growth times [Gyr] of Frosst+2026 for isolated collisionless discs in live haloes
        with np.errstate(invalid='ignore', divide='ignore'):
            ELN['tau_bar_F26eq11'] = 0.21 * SC['f_disc']**-4 * SC['t_orb']
            ELN['tau_bar_F26eq14'] = np.where(SC['sigz_tilde'] < 0.72, 0.13 * SC['f_disc']**-4 * SC['t_orb'] /
                                              (1 - SC['sigz_tilde'] / 0.72), np.inf)

        suffix = f"_chunk{args.chunk_id:04d}" if args.n_chunks > 1 else ""
        fn = OutBase+Dir+RunDir+fname+ext3+suffix+".hdf5"
        print('\n Writing to:', fn)
        os.makedirs(os.path.dirname(fn), exist_ok=True)
        with h5.File(fn, "w") as output:
            grp0 = output.create_group("Header")
            grp0.create_dataset('Redshift',       data=redshift)
            grp0.create_dataset('RBinEdges_rhalf', data=RBIN_EDGES)
            grp0.create_dataset('OP_Apertures_rhalf', data=np.array(OP_APERTURES, float))
            grp0.create_dataset('ChunkId',        data=args.chunk_id)
            grp0.create_dataset('NChunks',        data=args.n_chunks)
            grp0.create_dataset('NGalTotal',      data=n_gal)
            grp0.create_dataset('CellSizeKpc',    data=cell_size)
            grp0.create_dataset('NHalosSkipped',  data=len(skipped))
            grp0.create_dataset('NHalosIncluded', data=len(pass1) + len(pass2))
            for k, v in dict(FRAC_RD=FRAC_RD, R_SPH_FAC=R_SPH_FAC, NMIN_BIN=NMIN_BIN, Z_MID_KPC=Z_MID_KPC, Z_MID_FRAC=Z_MID_FRAC,
                             R_FIT_LO=R_FIT_LO, R_FIT_HI=R_FIT_HI, CIRC_MIN=CIRC_MIN, T_COLD_K=T_COLD,
                             VMAX_RANGE=VMAX_RANGE, G_KPC=G_KPC).items():
                grp0.attrs[k] = v
            grp0.attrs['PotentialTracers'] = pot_tracers
            grp0.attrs['description'] = (
                'Disc-stability properties following Frosst, Obreschkow & Ludlow (2026, MNRAS 547, stag363), from star '
                'and gas particles within R_SPH_FAC*r50 of input_halos.halo_centre, in the frame of the '
                'exclusive_sphere_50kpc stellar angular momentum and centre-of-mass velocity. Velocities [km/s], radii '
                '[kpc], masses [Msun], times [Gyr], energies [Msun (km/s)^2]. Vmax_SOAP: BoundSubhalo/MaximumCircularVelocity. '
                'Vc_pot: circular velocity from the midplane potential of stars+gas, Vc^2 = dPhi/dlnR. Disc mass counted '
                'as SOAP D/T: M* - 2 M*(v_phi<0). Rd: face-on radius enclosing 26.4 per cent of the disc mass. f_disc = '
                'Mdisc_2p2Rd / Mtot_2p2Rd, Mtot_2p2Rd = 2.2 Rd Vc_pot(2.2 Rd)^2/G. t_OP = Tmean/|W| (Ostriker & Peebles 1973) '
                'in a sphere of 2.2 Rd (also k r50): Tmean = kinetic energy of the mean rotation of stars, cold and hot gas '
                '(DM non-rotating), |W| = int Vc_pot^2 dM with M(r) = r Vc_pot^2/G. t_OP_F26: F26 eq. 8. sigz_tilde = sigma_z/<v_phi> and '
                't_orb = 2 pi Rd/<v_phi> in the bin Rd +/- 0.1 Rd (_Vc: normalised by Vc_pot(Rd)). eps_ELN = '
                'Vmax_SOAP/sqrt(G Mdisc_DT/Rd), Mdisc_DT = DT*M*(50 kpc) (variants: Rd_exp, r50/1.678, Vc_pot_max, '
                'vphi_stars_max, + MHI + MH2). tau_bar_F26eq11/eq14: predicted bar growth times. prof_*: profiles in cylindrical bins RBinEdges_rhalf*r50.')

            grp1 = output.create_group("HaloData")
            grp1.create_dataset('GlobalIndex', data=mine, dtype='int')
            grp1.create_dataset('TrackId',     data=np.asarray(TrackId)[mine], dtype='int')
            grp1.create_dataset('is_central',  data=np.asarray(is_central)[mine], dtype='int')
            grp1.create_dataset('Skipped',     data=np.isin(mine, skipped), dtype='bool')
            for name, arr in dict(r50_stars=r50[mine], Vmax_SOAP=vmax[mine], Vmax_SOAP_unsoftened=vmax_u[mine],
                                  R_Vmax_SOAP_unsoftened=r_vmax_u[mine], Mstar_50kpc=mstar[mine], DT=DT[mine],
                                  Mdisc_DT=Mdisc, MHI_50kpc=mHI[mine], MH2_50kpc=mH2[mine],
                                  Rd_r50=r50[mine] / EXP_RD).items():
                grp1.create_dataset(name, data=arr, dtype='float')
            for name, arr in {**SC, **ELN}.items():
                grp1.create_dataset(name, data=arr, dtype='float')
            for name, arr in PR.items():
                grp1.create_dataset('prof_' + name, data=arr, dtype='float')
        print(f' Done. Peak memory (main process): {peak_mem_gb():.1f} GB')

    sys.exit()
