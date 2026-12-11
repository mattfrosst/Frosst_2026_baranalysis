import numpy                        as     np
import h5py                         as     h5
import swiftsimio                   as     sw
import os
import sys
import argparse
import warnings
warnings.filterwarnings("ignore", category=RuntimeWarning, append=1)

# --------------------------------------------------------------------------
# Galaxy properties down to a low stellar particle threshold, for following the progenitors of the
# z = 0 barred / unbarred discs (and their controls) back in time past the 5000-particle limit of the
# bar catalogues (Stars_Mproj_Bar_Prof_, Gal_Table_).
#
# SOAP only: no particle data is read, so it runs in minutes per snapshot. Every quantity is defined
# exactly as in Calculate_Bar_Prof.py (same SOAP apertures and units) and written under the same
# dataset names, so the post-analysis can read these files in place of Stars_Mproj_Bar_Prof_ for
# everything except the bar measurements, which need >= 5000 star particles and are not computed here.
#
# Usage:  python Calculate_Gal_History.py --box L200_m6 --run THERMAL_AGN_m6 --snap 92 [--nstar-min 50]
# --------------------------------------------------------------------------

# --- Local test path ---
#BasePath     = "/Users/23229092/Documents/COLIBRE/" ; SnapBase = "colibre_"
#OutBase      = "/Users/23229092/Documents/COLIBRE/Frosst_2026_Outputs/"

# --- COSMA paths ---
BasePath     = "/cosma8/data/dp004/colibre/Runs/"   ; SnapBase = "colibre_"
OutBase      = "/cosma8/data/do019/dc-fros1/Frosst_2026_Outputs/"
BoxDir       = ["L200_m6/"]                         ; RunDir   = "THERMAL_AGN_m6/" ; snap = 127

fname        = "Gal_History_"

# ---- analysis Information ----
Nstar_min    = 50  # Minimum number of stellar particles (log M* ~ 8 in m6); the bar catalogues use 5e3
Nstar_max    = 1e10 # Maximum number of stellar particles

# --------------------------------------------------------------------------
# ---- Memory-friendly SOAP reads (as Calculate_Gal_Table.py) ----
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

def to(q, unit):
    q.convert_to_units(unit) ; q.convert_to_physical()
    return q.value

# ---- Runtime arguments ----
parser = argparse.ArgumentParser()
parser.add_argument("--box",  type=str, default=None, help=f"box directory (default: {BoxDir[0].rstrip('/')})")
parser.add_argument("--run",  type=str, default=None, help=f"run directory (default: {RunDir.rstrip('/')})")
parser.add_argument("--snap", type=int, default=snap, help=f"snapshot number to analyse (default: {snap})")
parser.add_argument("--nstar-min", type=float, default=Nstar_min, help=f"minimum star particles (default: {Nstar_min:g})")
args      = parser.parse_args()
if args.box is not None: BoxDir = [args.box.rstrip('/') + '/']
if args.run is not None: RunDir = args.run.rstrip('/') + '/'
snap      = args.snap
Nstar_min = args.nstar_min

for     idir,  Dir  in enumerate(BoxDir):

    ext4         = str(snap).zfill(4)
    ext3         = str(snap).zfill(3)
    soap_file    = BasePath+Dir+RunDir+"SOAP-HBT/halo_properties_"+ext4+".hdf5"

    print('SOAP file: ', soap_file)
    soap         = sw.load(soap_file)
    ScaleFactor  = soap.metadata.scale_factor

    # --- find all halos with Nstar_max >= Nstar >= Nstar_min (bound star particles, as the bar catalogues)
    Nstar_subhalo = soap.bound_subhalo.number_of_star_particles
    lhalo         = np.where((Nstar_subhalo >= Nstar_min) & (Nstar_subhalo <= Nstar_max))[0]
    del Nstar_subhalo ; free_column(soap.bound_subhalo, 'number_of_star_particles')
    print('- snapshot        :', snap, ' z =', round(1./ScaleFactor - 1, 3))
    print('  Number of galaxies selected: ', len(lhalo), ' (Nstar >= %g)' % Nstar_min)

    # --- HBT+ identifiers (TrackId links progenitors across snapshots)
    TrackId      = read_selected(soap.input_halos_hbtplus, 'track_id', lhalo)
    is_central   = read_selected(soap.input_halos, 'is_central', lhalo)

    # --- Bound subhalo
    nstar        = read_selected(soap.bound_subhalo, 'number_of_star_particles', lhalo)
    ngas         = read_selected(soap.bound_subhalo, 'number_of_gas_particles', lhalo)
    rhalf_stars  = to(read_selected(soap.bound_subhalo, 'half_mass_radius_stars', lhalo), 'kpc')
    kappa_co     = read_selected(soap.bound_subhalo, 'kappa_corot_stars', lhalo)

    # --- Exclusive sphere 50 kpc (as Stars_Mproj_Bar_Prof_)
    E            = soap.exclusive_sphere_50kpc
    mstar        = to(read_selected(E, 'stellar_mass', lhalo), 'Msun')
    mgas         = to(read_selected(E, 'gas_mass', lhalo), 'Msun')
    mH2          = to(read_selected(E, 'molecular_hydrogen_mass', lhalo), 'Msun')
    mHI          = to(read_selected(E, 'atomic_hydrogen_mass', lhalo), 'Msun')
    SFR          = to(read_selected(E, 'star_formation_rate', lhalo), 'Msun/yr')
    DT           = read_selected(E, 'disc_to_total_stellar_mass_fraction', lhalo)

    # --- Spherical overdensity 200 crit (zero for satellites in SOAP, as in the bar catalogues)
    S            = soap.spherical_overdensity_200_crit
    M200         = to(read_selected(S, 'total_mass', lhalo), 'Msun')
    r200         = to(read_selected(S, 'soradius', lhalo), 'kpc')

    # --- Write to hdf5 (dataset names as Stars_Mproj_Bar_Prof_/HaloData)
    fn = OutBase+Dir+RunDir+fname+ext3+".hdf5"
    print('\n Writing to:', fn)
    os.makedirs(os.path.dirname(fn), exist_ok=True)

    with h5.File(fn, "w") as output:
        grp0 = output.create_group("Header")
        grp1 = output.create_group("HaloData")
        grp0.create_dataset('Redshift',  data = 1./ScaleFactor - 1, dtype = 'float')
        grp0.create_dataset('Nstar_min', data = Nstar_min,          dtype = 'float')

        grp1.create_dataset('TrackId',        data = TrackId,              dtype = 'int')
        grp1.create_dataset('is_central',     data = is_central,           dtype = 'int')
        grp1.create_dataset('NumStellarPart', data = nstar,                dtype = 'int')
        grp1.create_dataset('NumGasPart',     data = ngas,                 dtype = 'int')
        grp1.create_dataset('StellarMass',    data = mstar,                dtype = 'float')
        grp1.create_dataset('GasMass',        data = mgas,                 dtype = 'float')
        grp1.create_dataset('H2Mass',         data = mH2,                  dtype = 'float')
        grp1.create_dataset('HIMass',         data = mHI,                  dtype = 'float')
        grp1.create_dataset('SFR_50kpc',      data = SFR,                  dtype = 'float')
        grp1.create_dataset('DT',             data = DT,                   dtype = 'float')
        grp1.create_dataset('kappa_co_stars', data = kappa_co,             dtype = 'float')
        grp1.create_dataset('r50_stars',      data = rhalf_stars,          dtype = 'float')
        grp1.create_dataset('M200',           data = M200,                 dtype = 'float')
        grp1.create_dataset('r200',           data = r200,                 dtype = 'float')

    print(' Done.')
