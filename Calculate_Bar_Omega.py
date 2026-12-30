from   Frosst_2026_fourieranalysis  import *
from   bar_particles                import *
from   colibre_utility              import *
import numpy                        as     np
import scipy                        as     scipy
import unyt                         as     unyt
import h5py                         as     h5
import swiftsimio                   as     sw
import scipy.optimize               as     sp_opt
import os
import sys
import time 
import itertools
import warnings
import matplotlib.pylab             as plt
warnings.filterwarnings("ignore", category=RuntimeWarning, append=1)

# --------------------------------------------------------------------------
# --- Local test path ---
#BasePath     = "/Users/23229092/Documents/COLIBRE/" ; SnapBase = "colibre_"
#BoxDir       = ["L012_m6/"]                         ; RunDir   = "THERMAL_AGN_m6/" ; snap = 127

# --- COSMA paths ---
BasePath     = "/cosma8/data/dp004/colibre/Runs/"   ; SnapBase = "colibre_"
#BoxDir       = ["L012_m6/"]                         ; RunDir   = "THERMAL_AGN_m6/" ; snap = 127
#BoxDir       = ["L050_m6/"]                         ; RunDir   = "THERMAL_AGN_m6/" ; snap = 123
#BoxDir       = ["L100_m6/"]                         ; RunDir   = "THERMAL_AGN_m6/" ; snap = 127
#BoxDir       = ["L200_m6/"]                         ; RunDir   = "THERMAL_AGN_m6/" ; snap = 127

#BoxDir       = ["L025_m5/"]                         ; RunDir   = "THERMAL_AGN_m5/" ; snap = 127
#BoxDir       = ["L025_m6/"]                         ; RunDir   = "THERMAL_AGN_m6/" ; snap = 127
BoxDir       = ["L025_m7/"]                         ; RunDir   = "THERMAL_AGN_m7/" ; snap = 127

# The particle selection (bound or all) is read from the Bar_Prof file, so it always matches it.
VERBOSE      = False # print a line per galaxy per snapshot sub-file (millions of lines for L200: keep off on COSMA)
fname        = "Stars_Mproj_Bar_Prof_"
rname        = "Stars_Mproj_Bar_Region_"
bname        = "Stars_Mproj_Bar_Omega_"

# ---- analysis Information ----
Nstar_min    = 5e3  # Minimum number of stellar particles
Nstar_max    = 1e10 # Maximum number of stellar particles

# --- optional command-line overrides of the box, run and snapshot set above,
# --- e.g. python Calculate_Bar_Omega.py --box L200_m6 --run THERMAL_AGN_m6 --snap 92
import argparse
parser = argparse.ArgumentParser()
parser.add_argument("--box",  type=str, default=None, help=f"box directory (default: {BoxDir[0].rstrip('/')})")
parser.add_argument("--run",  type=str, default=None, help=f"run directory (default: {RunDir.rstrip('/')})")
parser.add_argument("--snap", type=int, default=snap, help=f"snapshot number (default: {snap})")
parser.add_argument("--membership", type=str, default=None, help="SOAP membership files, with {snap} and {i}, if not in SOAP-HBT/membership_<snap>/")
parser.add_argument("--base-path", type=str, default=BasePath, help="directory of the runs")
parser.add_argument("--out-path",  type=str, default="/cosma8/data/do019/dc-fros1/Frosst_2026_Outputs/", help="directory of the outputs")
args   = parser.parse_args()
BasePath, OutPath = os.path.join(args.base_path, ''), os.path.join(args.out_path, '')
if args.box is not None: BoxDir = [args.box.rstrip('/') + '/']
if args.run is not None: RunDir = args.run.rstrip('/') + '/'
snap   = args.snap

for     idir,  Dir  in enumerate(BoxDir):

    ext4         = str(snap).zfill(4)
    ext3         = str(snap).zfill(3)

    Swiftfile    = BasePath+Dir+RunDir+"snapshots/"+SnapBase+ext4+"/colibre_"+ext4+".hdf5"

    soap_file    = BasePath+Dir+RunDir+"SOAP-HBT/halo_properties_"+ext4+".hdf5"
        
    # --- Read SOAP halo data 
    print('SOAP file: ', soap_file)
    soap          = sw.load(soap_file)

    # --- Read the selection data (Stellar and DM resolution)
    #NDM_subhalo   = soap.bound_subhalo.number_of_dark_matter_particles
    Nstar_subhalo = soap.bound_subhalo.number_of_star_particles

    # --- find all halos with Nstar_max >= Nstar >= Nstar_min (Using SOAP catalogs)
    lhalo         = np.where((Nstar_subhalo >= Nstar_min) & (Nstar_subhalo <= Nstar_max))[0]
    
    # --- Get some properties of the galaxies from SOAP
    # --- Bound subhalo: galaxy properties
    rhalf_stars       = soap.bound_subhalo.half_mass_radius_stars[lhalo]
    nstar             = soap.bound_subhalo.number_of_star_particles[lhalo]

    # --- Bulk stellar velocity of the galaxy
    velCOM_stars      = soap.exclusive_sphere_50kpc.stellar_centre_of_mass_velocity[lhalo]  # exclusive sphere: SO properties (e.g. SO/500_crit) are zero for satellites in SOAP

    # -- Inclusive sphere 50kpc: angular momentum
    # exclusive sphere: bound particles only; the inclusive sphere also counts host stars, whose motion
    # dominates near pericentre and tilts or flips the face-on frame of satellites
    angJ_stars        = soap.exclusive_sphere_50kpc.angular_momentum_stars[lhalo]

    # --- HBT halo properties
    halo_centre       = soap.input_halos.halo_centre[lhalo]
    TrackId           = soap.input_halos_hbtplus.track_id[lhalo]
    cat_index         = np.asarray(soap.input_halos.halo_catalogue_index[lhalo].value, dtype=np.int64)  # subhalo index used by the membership files

    # --- convert Units
    velCOM_stars.convert_to_units('km/s')          ; velCOM_stars.convert_to_physical()
    rhalf_stars.convert_to_units('kpc')            ; rhalf_stars.convert_to_physical()
    halo_centre.convert_to_units('kpc')            ; halo_centre.convert_to_physical()
    angJ_stars.convert_to_units('Msun*kpc*km/s')   ; angJ_stars.convert_to_physical()

    # --- Read the selection data, i.e., only galaxies with a bar identified.
    #fn = BasePath+Dir[:-1]+"_OutPuts/"+RunDir+rname+ext3+".hdf5"
    fn = OutPath+Dir+RunDir+rname+ext3+".hdf5"
    print('\n Reading:',fn)
    data     = h5.File(fn, "r")
    HaloData = data["HaloData"];

    # --- Read required bar region properties
    TrackId_analysed  = HaloData["TrackId"];
    R0bar_analysed    = HaloData["R0Bar_value"]
    R1bar_analysed    = HaloData["R1Bar_value"]
    maxA2_analysed    = HaloData["maxA2_value"]
    maxA1_analysed    = HaloData["maxA1_value"]
    RpeakA2_analysed  = HaloData["RpeakA2_value"]

    # --- Particle selection used for the profiles
    with h5.File(OutPath+Dir+RunDir+fname+ext3+".hdf5", "r") as prof:
        DoBound       = bool(prof["Header/DoBound"][()])
        for tid in (TrackId_analysed[:], prof["HaloData/TrackId"][:]):
            if not np.array_equal(tid, np.asarray(TrackId.value)):
                raise ValueError('The Bar_Prof and Bar_Region files do not match the SOAP selection: rerun them.')
        # star counts of the bar regions must be those of the current profiles, else the Region file is out of date
        ncum          = np.cumsum(np.nan_to_num(prof["Profiles/nB_stars"][:]), axis=1)
    isbar             = np.where(HaloData["isbarred"][:] > 0)[0]
    b0, b1            = HaloData["R0Bar_index"][:][isbar], HaloData["R1Bar_index"][:][isbar]
    nBar_prof         = ncum[isbar, b1] - np.where(b0 > 0, ncum[isbar, b0-1], 0)
    if not np.array_equal(nBar_prof, HaloData["nBar"][:][isbar]):
        raise ValueError('The Bar_Region file was not made from the current Bar_Prof file: rerun Calculate_Bar_Region.py.')
    files        = snapshot_files(os.path.dirname(Swiftfile), ext4)
    members      = membership_files(BasePath+Dir+RunDir, ext4, len(files), args.membership) if DoBound else None
    print(f' {len(files)} snapshot sub-files | bound stars only: {DoBound}')
    
    print('- snapshot        :',snap)
    print('  Number of galaxies selected: ',len(lhalo)) 
    
    # --- define arrays for output; n.b. we will normalise the positions by the half mass radius
    Nprof          = 41
    x_range        = [-1,1] # i.e., bins from 0.01Rhalf to 10Rhalf
    xbin           = np.linspace(x_range[0],x_range[1],Nprof)
    dx             = xbin[1] - xbin[0] # Bins are equally spaced in x
    xbin_linear    = np.append(0,10**xbin[:])
    print('xbin:', xbin, 'dx: ', dx, 'xbin_linear: ', xbin_linear)

    # --- number of stars in bar region bins (nB)
    nBar_stars       = np.zeros((len(lhalo)));

    # --- maximum bar strength within the bar region
    maxA2_stars      = np.zeros((len(lhalo)));

    # --- maximum m = 1 amplitude in the bar region, and radius of the A2 peak
    maxA1_stars      = np.zeros((len(lhalo)));
    RpeakA2_stars    = np.zeros((len(lhalo)));
    
    # --- mass weighted bin edges (left, right -> R0, R1) and middle (Rm)
    R0_stars = np.zeros((len(lhalo)));
    Rm_stars = np.zeros((len(lhalo)));
    R1_stars = np.zeros((len(lhalo)));

    # --- mass weighted 2nd fourier phase angle and error in bar region
    Phi2_stars    = np.zeros((len(lhalo)));
    Phi2err_stars = np.zeros((len(lhalo)));

    # --- mass weighted 2nd fourier position pattern speed and error in bar region
    Omega_stars    = np.zeros((len(lhalo)));
    Omegaerr_stars = np.zeros((len(lhalo)));

    # --- statistical correlation between ψ and Ω in bar region
    Cov_stars = np.zeros((len(lhalo)));
    
    # --- Snapshot information
    meta_data    = sw.load(Swiftfile).metadata
    ScaleFactor  = meta_data.scale_factor
    boxsize      = meta_data.boxsize * ScaleFactor
    boxsize.convert_to_units('kpc')
    Rcut         = 50.

    # --- Pattern speed of every galaxy with a bar region
    barred = np.where(R1bar_analysed[:] > 0.1)[0]
    ndone  = 0
    for ihalo, pos_gal, vel_gal, mass_gal in iterate_galaxies(files, halo_centre.value, boxsize.value, Rcut, members, cat_index, wanted=barred):
        r50     = rhalf_stars[ihalo].value
        vel_gal = vel_gal - velCOM_stars[ihalo,:].value

        # --- align galaxy with z-component of AM within 50kpc
        trans   = rotation_matrix_from_vectors(angJ_stars[ihalo,:].value, [0,0,1])   # Transformation Matrix
        pos_gal = (trans @ pos_gal.T).T / r50                                  # norm by stellar half mass radius, units: rhalf
        vel_gal = (trans @ vel_gal.T).T                                        # units: km/s

        # Fourier analysis on bar region
        bar_tool = FourierMethodFast(mass_gal, pos_gal[:,0], pos_gal[:,1], vel_gal[:,0], vel_gal[:,1])
        binOmega = bar_tool.analyseOmega(xbin_linear, R0bar_analysed[ihalo], R1bar_analysed[ihalo], tophat=True)
        if VERBOSE:
            print('analyseOmega', TrackId[ihalo], binOmega)

        # --- Save data.                                               # UNITS (notes)
        nBar_stars[ihalo]     = binOmega[0]                            # dimensionless (particle count)
        maxA2_stars[ihalo]    = maxA2_analysed[ihalo]                  # dimensionless (A2 is a ratio)
        maxA1_stars[ihalo]    = maxA1_analysed[ihalo]                  # dimensionless (A1 is a ratio)
        RpeakA2_stars[ihalo]  = RpeakA2_analysed[ihalo]                # rhalf
        R0_stars[ihalo]       = binOmega[1]                            # rhalf
        Rm_stars[ihalo]       = binOmega[2]                            # rhalf
        R1_stars[ihalo]       = binOmega[3]                            # rhalf
        Phi2_stars[ihalo]     = binOmega[4]                            # radians
        Phi2err_stars[ihalo]  = binOmega[5]                            # radians
        Omega_stars[ihalo]    = binOmega[6] / r50                      # km/s/kpc
        Omegaerr_stars[ihalo] = binOmega[7] / r50                      # km/s/kpc
        Cov_stars[ihalo]      = binOmega[8]                            # correlation coefficient
        ndone += 1
    print(f' pattern speed measured for {ndone}/{len(barred)} galaxies with a bar region', flush=True)

    print('nBar:',  nBar_stars)
    print('A2max:', maxA2_stars)
    print('Rbar:',  R1_stars)
    print('PAbar:', Phi2_stars)
    print('Obar:',  Omega_stars)
    
    # --- Write to hdf5
    #fn = BasePath+Dir[:-1]+"_OutPuts/"+RunDir+bname+ext3+".hdf5"                  #Local path
    fn = OutPath+Dir+RunDir+bname+ext3+".hdf5" #COSMA path
    print('\n Writing to:',fn)

    output  = h5.File(fn, "w")
    grp0    = output.create_group("Header")
    grp1    = output.create_group("HaloData")

    dset    = grp0.create_dataset('Redshift',       data = 1./ScaleFactor - 1,            dtype = 'float')

    dset    = grp1.create_dataset('TrackId',        data = TrackId,                       dtype = 'int')
    dset    = grp1.create_dataset('nBar_stars_dimless',    data = nBar_stars,             dtype='float')
    dset    = grp1.create_dataset('maxA2_stars_dimless',   data = maxA2_stars,            dtype='float')
    dset    = grp1.create_dataset('maxA1_stars_dimless',   data = maxA1_stars,            dtype='float')
    dset    = grp1.create_dataset('RpeakA2_stars_rhalf',   data = RpeakA2_stars,          dtype='float')
    dset    = grp1.create_dataset('R0_stars_rhalf',        data = R0_stars,               dtype='float')
    dset    = grp1.create_dataset('Rm_stars_rhalf',        data = Rm_stars,               dtype='float')
    dset    = grp1.create_dataset('R1_stars_rhalf',        data = R1_stars,               dtype='float')
    dset    = grp1.create_dataset('Phi2_stars_radians',    data = Phi2_stars,             dtype='float')
    dset    = grp1.create_dataset('Phi2err_stars_radians', data = Phi2err_stars,          dtype='float')
    dset    = grp1.create_dataset('Omega_stars_kmskpc',    data = Omega_stars,            dtype='float')
    dset    = grp1.create_dataset('Omegaerr_stars_kmskpc', data = Omegaerr_stars,         dtype='float')
    dset    = grp1.create_dataset('Cov_stars_dimless',     data = Cov_stars,              dtype='float')
    
    output.close()


plt.show()    
sys.exit() ###################################################################

