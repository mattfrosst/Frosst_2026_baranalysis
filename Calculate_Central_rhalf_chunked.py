import os
import sys
import argparse
import resource
import warnings
from   collections                  import defaultdict
from   concurrent.futures           import ProcessPoolExecutor, as_completed
import numpy                        as     np
import unyt
import h5py                         as     h5
import swiftsimio                   as     sw
from   scipy.spatial                import cKDTree
warnings.filterwarnings("ignore", category=RuntimeWarning, append=1)

# --------------------------------------------------------------------------
# Central (aperture) properties of every galaxy: stars, gas, black holes and dark matter within
# 3D spheres of 0.5, 1, 2 and 3 r50_stars.
#
# Companion to Calculate_fDM_rhalf_chunked.py: the same galaxies (Nstar selection), the same centre
# (input_halos.halo_centre), the same 3D spheres and the same particle selection (ALL particles in
# the sphere, bound or not). So e.g.
#     f_gas(<r50) = mgas_1r50 / mstar_1r50     and     fDM_1r50 = mstar_1r50 / mdm_1r50
# are measured in exactly the same aperture as the fDM catalogue (whose mstar/mdm_1r50 they should
# reproduce, apart from the galaxies that script skipped).
#
# WHAT IS STORED (per aperture, suffix _<k>r50, e.g. mgas_1r50, age_mw_0.5r50):
#   * aperture SUMS of every quantity in FIELDS below (masses, luminosities, SFRs, counts, and
#     mass- or light-weighted sums such as m*age, so that any weighted mean can be rebuilt), and
#   * DERIVED quantities (DERIVED below): gas, HI, H2 fractions, mass- and light-weighted stellar
#     ages, stellar and gas metallicities, [Fe/H], [O/H], mass-weighted gas temperature, fDM, ...
#   Units: masses [Msun], SFR and BH accretion rate [Msun/yr], ages [Gyr], temperatures [K],
#   luminosities in the snapshot's (dimensionless, rest-frame dust-free AB) GAMA-band units.
#
# ADDING A QUANTITY: add one line to the relevant FIELDS[...] list (a name and a function of the
# swiftsimio particle group and the dict of already-computed columns), and, if wanted, a derived
# ratio to DERIVED. A field that a run does not have becomes NaN and is listed in the header
# ('MissingFields'), instead of crashing the job.
#
# CELL-BATCHED, as Calculate_Gas_Prof.py (rather than Calculate_fDM_rhalf_chunked.py, which skips
# galaxies whose sphere crosses a cell boundary and so biases against large galaxies):
#   * each galaxy is assigned to its home top-level SWIFT cell (3.125 Mpc for L200_m6);
#   * pass 1: every occupied cell is read once (spatial mask, no padding) and all galaxies whose
#     3 r50 sphere fits inside that cell are measured from that one read;
#   * pass 2: galaxies whose sphere crosses a cell boundary get their own small masked read;
#   * galaxies whose sphere crosses the box edge (~0.01%) are skipped (NaN), flagged and counted;
#   * reads run in parallel worker processes (SLURM_CPUS_PER_TASK);
#   * --chunk-id / --n-chunks split the galaxies by home cell, so each array task reads its own
#     cells. Combine the chunks with merge_Central_chunks.py.
#
# Usage:  python Calculate_Central_rhalf_chunked.py --box L200_m6 --snap 127 --chunk-id 0 --n-chunks 8
#         (--box sets volume and resolution; --run defaults to THERMAL_AGN_<resolution>; omit both for the
#          defaults set below)
# --------------------------------------------------------------------------

# ---- Simulation information ----
# --- Local test path ---
#BasePath     = "/Users/matthewfrosst/Documents/COLIBRE/" ; SnapBase = "colibre_"
#BoxDir       = ["L012_m6/"]                         ; RunDir   = "THERMAL_AGN_m6/" ; snap = 127
#OutBase      = "/Users/matthewfrosst/Documents/COLIBRE/Frosst_2026_Outputs/"

# --- COSMA paths ---
BasePath     = "/cosma8/data/dp004/colibre/Runs/"   ; SnapBase = "colibre_"
OutBase      = "/cosma8/data/do019/dc-fros1/Frosst_2026_Outputs/"
BoxDir       = ["L200_m6/"]                         ; RunDir   = "THERMAL_AGN_m6/" ; snap = 127

fname        = "Central_"

# ---- analysis Information ----
Nstar_min    = 5e3   # same selection as the fDM and bar catalogues
Nstar_max    = 1e10
APERTURES    = [0.5, 1, 2, 3]   # sphere radii in units of r50_stars
DO_DM        = True             # dark matter dominates the read volume; set False to save memory/time

T_COLD       = 10**4.5          # [K] "cold" gas:  T < T_COLD
T_HOT        = 10**5.5          # [K] "hot"  gas:  T > T_HOT
AGE_YOUNG    = 0.1              # [Gyr] "young" stars: age < AGE_YOUNG

# Solar abundances (Asplund et al. 2009; mass fractions) for [Fe/H] and [O/H]
X_H_SUN, X_O_SUN, X_FE_SUN = 0.7381, 5.73e-3, 1.29e-3

N_WORKERS    = int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 1))

# --------------------------------------------------------------------------
# ---- Field registry -------------------------------------------------------
# Particle quantities summed within each aperture. Each entry: (name, function(group, cols)),
# where `group` is the swiftsimio particle group and `cols` the dict of columns computed so far
# for this particle type (so later entries can reuse e.g. the masses). Order matters only for
# that reuse. Every function returns a 1D numpy array (physical units, see header).

def val(x, unit=None):
    # swiftsimio/unyt array -> physical numpy array in `unit`; plain arrays pass through.
    if hasattr(x, 'convert_to_physical'):
        x = x.to_physical()
    if unit is not None and hasattr(x, 'to_value'):
        return np.asarray(x.to_value(unit), dtype=float)
    return np.asarray(x, dtype=float)

def named(group, field, name, index):
    # One column of a named-column field (e.g. element_mass_fractions.iron), robust to the
    # column-naming convention of the installed swiftsimio version.
    obj = getattr(group, field)
    for n in (name, name.lower(), name.capitalize()):
        if hasattr(obj, n):
            return val(getattr(obj, n))
    return val(obj)[:, index]

def age_gyr(g, c):
    if hasattr(g, 'ages'):
        return val(g.ages, 'Gyr')
    raise AttributeError('no stellar ages')

FIELDS = {
    'stars': [
        ('mstar',        lambda g, c: val(g.masses, 'Msun')),
        ('minit',        lambda g, c: val(g.initial_masses, 'Msun')),
        ('nstar',        lambda g, c: np.ones(len(c['mstar']))),
        ('_age',         age_gyr),                                                  # helper, not stored
        ('m_age',        lambda g, c: c['mstar'] * c['_age']),                      # -> age_mw
        ('m_age2',       lambda g, c: c['mstar'] * c['_age']**2),                   # -> age_sd
        ('mstar_young',  lambda g, c: c['mstar'] * (c['_age'] < AGE_YOUNG)),
        ('mZ_star',      lambda g, c: c['mstar'] * val(g.metal_mass_fractions)),
        ('mH_star',      lambda g, c: c['mstar'] * named(g, 'element_mass_fractions', 'hydrogen', 0)),
        ('mO_star',      lambda g, c: c['mstar'] * named(g, 'element_mass_fractions', 'oxygen', 4)),
        ('mFe_star',     lambda g, c: c['mstar'] * named(g, 'element_mass_fractions', 'iron', 8)),
        ('L_u',          lambda g, c: named(g, 'luminosities', 'GAMA_u', 0)),
        ('L_g',          lambda g, c: named(g, 'luminosities', 'GAMA_g', 1)),
        ('L_r',          lambda g, c: named(g, 'luminosities', 'GAMA_r', 2)),
        ('L_i',          lambda g, c: named(g, 'luminosities', 'GAMA_i', 3)),
        ('L_K',          lambda g, c: named(g, 'luminosities', 'GAMA_K', 8)),
        ('Lr_age',       lambda g, c: c['L_r'] * c['_age']),                        # -> age_rw
    ],
    'gas': [
        ('mgas',         lambda g, c: val(g.masses, 'Msun')),
        ('ngas',         lambda g, c: np.ones(len(c['mgas']))),
        ('_XH',          lambda g, c: named(g, 'element_mass_fractions', 'hydrogen', 0)),
        ('mHI',          lambda g, c: c['mgas'] * c['_XH'] * named(g, 'species_fractions', 'HI', 1)),
        ('mH2',          lambda g, c: c['mgas'] * c['_XH'] * 2.0 * named(g, 'species_fractions', 'H2', 7)),
        ('sfr',          lambda g, c: np.clip(val(g.star_formation_rates, unyt.Msun/unyt.yr), 0, None)),
        ('sfr_avg0',     lambda g, c: np.clip(val(g.averaged_star_formation_rates, unyt.Msun/unyt.yr)[:, 0], 0, None)),
        ('sfr_avg1',     lambda g, c: np.clip(val(g.averaged_star_formation_rates, unyt.Msun/unyt.yr)[:, 1], 0, None)),
        ('mgas_sf',      lambda g, c: c['mgas'] * (c['sfr'] > 0)),
        ('_T',           lambda g, c: val(g.temperatures, 'K')),
        ('mgas_cold',    lambda g, c: c['mgas'] * (c['_T'] < T_COLD)),
        ('mgas_hot',     lambda g, c: c['mgas'] * (c['_T'] > T_HOT)),
        ('m_T',          lambda g, c: c['mgas'] * c['_T']),                          # -> T_mw
        ('mZ_gas',       lambda g, c: c['mgas'] * val(g.metal_mass_fractions)),
        ('mH_gas',       lambda g, c: c['mgas'] * c['_XH']),
        ('mO_gas',       lambda g, c: c['mgas'] * named(g, 'element_mass_fractions', 'oxygen', 4)),
        ('mFe_gas',      lambda g, c: c['mgas'] * named(g, 'element_mass_fractions', 'iron', 8)),
        ('sfr_Z',        lambda g, c: c['sfr'] * val(g.metal_mass_fractions)),       # -> Z_gas_sfw
        ('mdust',        lambda g, c: c['mgas'] * val(g.total_dust_mass_fractions)),
    ],
    'black_holes': [
        ('mbh',          lambda g, c: val(g.subgrid_masses, 'Msun')),
        ('mdot_bh',      lambda g, c: val(g.accretion_rates, unyt.Msun/unyt.yr)),
        ('nbh',          lambda g, c: np.ones(len(c['mbh']))),
    ],
    'dark_matter': [
        ('mdm',          lambda g, c: val(g.masses, 'Msun')),
        ('ndm',          lambda g, c: np.ones(len(c['mdm']))),
    ],
}
PTYPES = [p for p in FIELDS if DO_DM or p != 'dark_matter']

# Derived quantities, computed per aperture from the sums: name -> function(sums dict)
def ratio(a, b):
    with np.errstate(divide='ignore', invalid='ignore'):
        return np.where(b > 0, a / b, np.nan)

DERIVED = {
    'fgas':      lambda s: ratio(s['mgas'], s['mstar']),
    'fHI':       lambda s: ratio(s['mHI'], s['mstar']),
    'fH2':       lambda s: ratio(s['mH2'], s['mstar']),
    'fcold':     lambda s: ratio(s['mgas_cold'], s['mstar']),
    'sSFR':      lambda s: ratio(s['sfr'], s['mstar']),                              # [1/yr]
    'tdep_H2':   lambda s: ratio(s['mH2'], s['sfr']) / 1e9,                          # [Gyr]
    'age_mw':    lambda s: ratio(s['m_age'], s['mstar']),                            # [Gyr]
    'age_sd':    lambda s: np.sqrt(np.clip(ratio(s['m_age2'], s['mstar']) - ratio(s['m_age'], s['mstar'])**2, 0, None)),
    'age_rw':    lambda s: ratio(s['Lr_age'], s['L_r']),                             # [Gyr]
    'f_young':   lambda s: ratio(s['mstar_young'], s['mstar']),
    'Z_star':    lambda s: ratio(s['mZ_star'], s['mstar']),
    'FeH_star':  lambda s: np.log10(ratio(s['mFe_star'], s['mH_star']) / (X_FE_SUN / X_H_SUN)),
    'OH_star':   lambda s: np.log10(ratio(s['mO_star'], s['mH_star']) / (X_O_SUN / X_H_SUN)),
    'Z_gas':     lambda s: ratio(s['mZ_gas'], s['mgas']),
    'Z_gas_sfw': lambda s: ratio(s['sfr_Z'], s['sfr']),
    'OH_gas':    lambda s: 12 + np.log10(ratio(s['mO_gas'], s['mH_gas']) / 16.0),    # 12 + log(O/H), by number
    'FeH_gas':   lambda s: np.log10(ratio(s['mFe_gas'], s['mH_gas']) / (X_FE_SUN / X_H_SUN)),
    'DtG':       lambda s: ratio(s['mdust'], s['mgas']),
    'T_mw':      lambda s: ratio(s['m_T'], s['mgas']),                               # [K]
    'g_r':       lambda s: -2.5 * np.log10(ratio(s['L_g'], s['L_r'])),               # rest-frame, dust-free
    'u_r':       lambda s: -2.5 * np.log10(ratio(s['L_u'], s['L_r'])),
    'fDM':       lambda s: ratio(s['mstar'], s['mdm']) if 'mdm' in s else np.full(len(s['mstar']), np.nan),
}

def stored(ptype):
    return [n for n, _ in FIELDS[ptype] if not n.startswith('_')]
COLUMNS = [n for p in PTYPES for n in stored(p)]

# --------------------------------------------------------------------------
# ---- Memory-friendly SOAP reads (as in Calculate_Gal_Table.py) ----
def free_column(group, name):
    try:
        delattr(group, name)               # swiftsimio's deleter resets its cached copy
    except AttributeError:
        setattr(group, '_' + name, None)   # fallback: clear the cache attribute directly

def read_selected(group, name, idx):
    full = getattr(group, name)
    sel  = full[idx]
    del full
    free_column(group, name)
    return sel

def peak_mem_gb():
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / 1e9 if sys.platform == 'darwin' else peak / 1e6   # bytes on macOS, kB on Linux

# --------------------------------------------------------------------------
# ---- Particle reads and aperture sums ----
def particle_columns(group, ptype, missing):
    # Evaluate FIELDS[ptype] for one particle group. Returns (positions [kpc, physical], weights
    # (N, n_stored)). Fields that fail (absent in this run) become NaN and are added to `missing`.
    pos = group.coordinates ; pos.convert_to_units('kpc') ; pos.convert_to_physical()
    pos = np.asarray(pos.value, dtype=float)
    cols = {}
    for name, fn in FIELDS[ptype]:
        try:
            cols[name] = np.asarray(fn(group, cols), dtype=float).reshape(len(pos))
        except Exception:
            cols[name] = np.full(len(pos), np.nan)
            missing.add(name)
    W = np.column_stack([cols[n] for n in stored(ptype)]) if len(pos) else np.zeros((0, len(stored(ptype))))
    return pos, W

def load_region(Swiftfile, lo_comov, hi_comov):
    region = [[lo_comov[k], hi_comov[k]] * unyt.kpc for k in range(3)]
    try:
        mask = sw.mask(Swiftfile, spatial_only=True, safe_padding=False)
    except TypeError:
        mask = sw.mask(Swiftfile, spatial_only=True)
    mask.constrain_spatial(region)
    data = sw.load(Swiftfile, mask=mask)
    missing, parts = set(), {}
    for p in PTYPES:
        parts[p] = particle_columns(getattr(data, p), p, missing)
    return parts, missing

def sums_in_spheres(tree, pos, weights, c, r50):
    # Sum `weights` within spheres of APERTURES * r50 about c -> (n_apertures, n_weights).
    out = np.zeros((len(APERTURES), weights.shape[1]))
    if tree is None:
        return out
    idx = tree.query_ball_point(c, APERTURES[-1] * r50)
    if len(idx) == 0:
        return out
    d2 = np.sum((pos[idx] - c)**2, axis=1)
    w  = weights[idx]
    for a, fac in enumerate(APERTURES):
        out[a] = w[d2 <= (fac * r50)**2].sum(axis=0)
    return out

def measure_particles(parts, halo_list):
    # Measure every galaxy in halo_list from one set of particles (no periodic wrap needed: each
    # read is a region inside the box that contains the galaxies' whole spheres).
    # halo_list entries: (local_i, centre_phys[3], r50). Returns [(local_i, (n_apertures, n_columns))].
    trees = {p: (cKDTree(parts[p][0]) if len(parts[p][0]) else None) for p in PTYPES}
    results = []
    for (local_i, c, r50) in halo_list:
        v = np.concatenate([sums_in_spheres(trees[p], parts[p][0], parts[p][1], c, r50) for p in PTYPES], axis=1)
        results.append((local_i, v))
    return results

def measure_region(task):
    # Worker: read one region and measure every galaxy assigned to it.
    (Swiftfile, lo_comov, hi_comov, halo_list) = task
    parts, missing = load_region(Swiftfile, lo_comov, hi_comov)
    n_loaded = sum(len(parts[p][0]) for p in PTYPES)
    return measure_particles(parts, halo_list), missing, n_loaded, peak_mem_gb()

def assign_cells(centres_comov, r_comov, cell_size, n_cells, boxsize):
    # Home cell of each galaxy, and whether its sphere fits inside that cell (pass 1),
    # only crosses cell boundaries (pass 2) or crosses the box edge (skipped).
    idx   = np.floor(centres_comov / cell_size).astype(int) % n_cells
    local = centres_comov - idx * cell_size
    r     = r_comov[:, None]
    inside   = np.all((local - r >= 0.0) & (local + r <= cell_size), axis=1)
    box_edge = np.any((centres_comov - r < 0.0) | (centres_comov + r > boxsize), axis=1)
    flat  = (idx[:, 0] * n_cells + idx[:, 1]) * n_cells + idx[:, 2]
    return idx, flat, inside, box_edge

def aperture_tag(fac):
    return f'{fac:g}r50'

def output_arrays(vals):
    # vals: (N, n_apertures, n_columns) sums -> dict of 1D output datasets (sums + derived).
    out = {}
    for a, fac in enumerate(APERTURES):
        s = {n: vals[:, a, k] for k, n in enumerate(COLUMNS)}
        for n, arr in s.items():
            out[f'{n}_{aperture_tag(fac)}'] = arr
        for n, fn in DERIVED.items():
            try:
                with np.errstate(all='ignore'):
                    out[f'{n}_{aperture_tag(fac)}'] = np.asarray(fn(s), dtype=float)
            except KeyError:
                pass   # derived quantity needs a column that is switched off (e.g. DO_DM = False)
    return out

# --------------------------------------------------------------------------
if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument("--snap", type=int, default=snap,
                        help=f"snapshot number to analyse (default: {snap}, set at the top of this script)")
    parser.add_argument("--chunk-id", type=int, default=0)
    parser.add_argument("--n-chunks", type=int, default=1)
    parser.add_argument("--box",  type=str, default=None, help=f"volume and resolution, e.g. L025_m7 (default: {BoxDir[0].rstrip('/')})")
    parser.add_argument("--run",  type=str, default=None, help="run directory (default: THERMAL_AGN_<resolution of --box>, "
                                                               f"or {RunDir.rstrip('/')} if --box is not given)")
    args = parser.parse_args()
    if args.box is not None: BoxDir = [args.box.rstrip('/') + '/']
    if args.run is not None:
        RunDir = args.run.rstrip('/') + '/'
    elif args.box is not None:                                  # e.g. L025_m7 -> THERMAL_AGN_m7
        RunDir = 'THERMAL_AGN_' + BoxDir[0].rstrip('/').split('_')[-1] + '/'
    print(f'Run: {BoxDir[0]}{RunDir}  snapshot {args.snap}')
    snap = args.snap

    for idir, Dir in enumerate(BoxDir):

        ext4 = str(snap).zfill(4)
        ext3 = str(snap).zfill(3)
        Swiftfile = BasePath+Dir+RunDir+"snapshots/"+SnapBase+ext4+"/colibre_"+ext4+".hdf5"
        soap_file = BasePath+Dir+RunDir+"SOAP-HBT/halo_properties_"+ext4+".hdf5"

        # --- Read SOAP halo data (all selected galaxies; the chunk is chosen by home cell below)
        print('SOAP file: ', soap_file)
        soap = sw.load(soap_file)

        Nstar_subhalo = soap.bound_subhalo.number_of_star_particles
        lhalo = np.where((Nstar_subhalo >= Nstar_min) & (Nstar_subhalo <= Nstar_max))[0]
        del Nstar_subhalo ; free_column(soap.bound_subhalo, 'number_of_star_particles')
        n_gal = len(lhalo)
        print('- snapshot        :', snap)
        print('  Number of galaxies selected: ', n_gal)
        print('  Particle types:', PTYPES, '  apertures [r50]:', APERTURES)

        rhalf_stars = read_selected(soap.bound_subhalo, 'half_mass_radius_stars', lhalo)
        halo_centre = read_selected(soap.input_halos, 'halo_centre', lhalo)
        is_central  = read_selected(soap.input_halos, 'is_central', lhalo)
        TrackId     = read_selected(soap.input_halos_hbtplus, 'track_id', lhalo)

        rhalf_stars.convert_to_units('kpc') ; rhalf_stars.convert_to_physical()
        halo_centre.convert_to_units('kpc') ; halo_centre.convert_to_physical()
        print(f'  Peak memory after SOAP reads: {peak_mem_gb():.1f} GB')

        r50      = rhalf_stars.value
        centres  = halo_centre.value
        r_search = max(APERTURES) * r50

        # --- Cell grid (metadata only, no particle data) ---
        mask0       = sw.mask(Swiftfile, spatial_only=True)
        meta        = mask0.metadata
        ScaleFactor = float(meta.scale_factor)
        redshift    = 1.0/ScaleFactor - 1.0
        cell_size   = float(mask0.cell_size.to('kpc').value[0])                 # comoving kpc
        box_comov   = meta.boxsize.copy() ; box_comov.convert_to_units('kpc')
        box_comov   = float(box_comov.value[0])
        n_cells     = int(round(box_comov / cell_size))
        print(f'  Cell size: {cell_size:.1f} comoving kpc ({n_cells}^3 cells); using {N_WORKERS} workers')

        c_comov = centres / ScaleFactor
        r_comov = r_search / ScaleFactor
        cell_idx, cell_flat, inside, box_edge = assign_cells(c_comov, r_comov, cell_size, n_cells, box_comov)

        # --- This chunk's galaxies: chosen by home cell, so chunks read disjoint cells ---
        in_chunk = (cell_flat % args.n_chunks) == args.chunk_id
        mine     = np.where(in_chunk)[0]
        pass1    = mine[inside[mine]]
        pass2    = mine[~inside[mine] & ~box_edge[mine]]
        skipped  = mine[~inside[mine] & box_edge[mine]]
        print(f'  chunk {args.chunk_id}/{args.n_chunks}: {len(mine)} galaxies '
              f'({len(pass1)} inside their home cell, {len(pass2)} crossing a cell boundary, '
              f'{len(skipped)} skipped at the box edge)')

        # --- Tasks: one per occupied cell (pass 1), one per boundary-crossing galaxy (pass 2) ---
        cell_groups = defaultdict(list)
        for i in pass1:
            cell_groups[tuple(cell_idx[i])].append((i, centres[i], r50[i]))
        tasks = []
        for idx, halo_list in cell_groups.items():
            lo = np.array(idx) * cell_size
            tasks.append((Swiftfile, lo, lo + cell_size, halo_list))
        for i in pass2:
            tasks.append((Swiftfile, c_comov[i] - r_comov[i], c_comov[i] + r_comov[i], [(i, centres[i], r50[i])]))
        tasks.sort(key=lambda t: -len(t[3]))   # biggest cells first, for load balancing
        print(f'  {len(cell_groups)} cell reads + {len(pass2)} single-galaxy reads')

        # --- output arrays for this chunk (NaN = not measured) ---
        vals    = np.full((len(mine), len(APERTURES), len(COLUMNS)), np.nan)
        row_of  = {g: k for k, g in enumerate(mine)}   # global index -> row in this chunk's arrays
        missing = set()

        max_loaded, max_rss, n_done = 0, 0.0, 0
        with ProcessPoolExecutor(max_workers=N_WORKERS) as pool:
            futures = [pool.submit(measure_region, t) for t in tasks]
            for it, fut in enumerate(as_completed(futures)):
                results, miss, n_loaded, worker_rss = fut.result()
                missing |= miss
                for (i, v) in results:
                    vals[row_of[i]] = v
                n_done += len(results)
                max_loaded = max(max_loaded, n_loaded); max_rss = max(max_rss, worker_rss)
                if (it + 1) % 200 == 0 or it + 1 == len(tasks):
                    print(f'  ... {it+1}/{len(tasks)} reads done, {n_done}/{len(pass1)+len(pass2)} galaxies '
                          f'(max particles in one read: {max_loaded}, max worker memory: {max_rss:.1f} GB)', flush=True)
        if missing:
            print('  WARNING: fields not available in this run (stored as NaN):', sorted(missing))

        # --- Write to hdf5 ---
        suffix = f"_chunk{args.chunk_id:04d}" if args.n_chunks > 1 else ""
        fn = OutBase+Dir+RunDir+fname+ext3+suffix+".hdf5"
        print('\n Writing to:', fn)
        os.makedirs(os.path.dirname(fn), exist_ok=True)
        with h5.File(fn, "w") as output:
            grp0 = output.create_group("Header")
            grp0.create_dataset('Redshift',        data=redshift)
            grp0.create_dataset('Apertures_rhalf', data=np.array(APERTURES, float))
            grp0.create_dataset('ChunkId',         data=args.chunk_id)
            grp0.create_dataset('NChunks',         data=args.n_chunks)
            grp0.create_dataset('NGalTotal',       data=n_gal)
            grp0.create_dataset('CellSizeKpc',     data=cell_size)
            grp0.create_dataset('NHalosSkipped',   data=len(skipped))
            grp0.create_dataset('NHalosIncluded',  data=len(pass1) + len(pass2))
            grp0.create_dataset('MissingFields',   data=np.array(sorted(missing), dtype='S'))
            grp0.attrs['T_COLD_K'] = T_COLD ; grp0.attrs['T_HOT_K'] = T_HOT ; grp0.attrs['AGE_YOUNG_Gyr'] = AGE_YOUNG
            grp0.attrs['description'] = (
                'Aperture properties within 3D spheres of Apertures_rhalf * r50_stars about input_halos.halo_centre '
                '(all particles, as the fDM catalogue). Datasets are <quantity>_<k>r50. Sums: masses [Msun], SFR and '
                'BH accretion [Msun/yr], m_age/Lr_age [Msun Gyr, L Gyr], m_T [Msun K], luminosities (GAMA bands, '
                'dust-free AB units), particle counts. Derived: fgas, fHI, fH2, fcold (/mstar), sSFR [1/yr], tdep_H2 '
                '[Gyr], age_mw/age_sd/age_rw [Gyr], f_young, Z_star, Z_gas (mass-weighted), Z_gas_sfw (SFR-weighted), '
                '[Fe/H], [O/H] (Asplund+09), OH_gas = 12+log(O/H), DtG, T_mw [K], g_r, u_r, fDM = mstar/mdm. '
                'GlobalIndex is the position in the full Nstar-selected galaxy list.')

            grp1 = output.create_group("HaloData")
            grp1.create_dataset('GlobalIndex', data=mine,                         dtype='int')
            grp1.create_dataset('TrackId',     data=np.asarray(TrackId)[mine],    dtype='int')
            grp1.create_dataset('is_central',  data=np.asarray(is_central)[mine], dtype='int')
            grp1.create_dataset('r50_stars',   data=r50[mine],                    dtype='float')
            grp1.create_dataset('Skipped',     data=np.isin(mine, skipped),       dtype='bool')
            for name, arr in output_arrays(vals).items():
                grp1.create_dataset(name, data=arr, dtype='float')
        print(f' Done. Peak memory (main process): {peak_mem_gb():.1f} GB')

    sys.exit()
