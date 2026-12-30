import os
import re
import numpy                        as     np
import h5py                         as     h5
import swiftsimio                   as     sw
from   periodic_kdtree              import PeriodicCKDTree

# --------------------------------------------------------------------------
# Star-particle selection shared by Calculate_Bar_Prof.py and Calculate_Bar_Omega.py, so that both
# measure exactly the same particles.
#
#   * iterate_galaxies() yields each galaxy ONCE, with its stars from every snapshot sub-file.
#     (Previously each sub-file overwrote the last, so galaxies straddling two files were measured
#     from a fragment of their stars.) Only galaxies still waiting for a later file are held in memory.
#   * given the membership files, it keeps only stars bound to the galaxy's own subhalo (SOAP membership files), which
#     removes companions and, for satellites, the stars of the host.
#   * stellar_centre() finds the centre of the stellar body. It is a diagnostic only: positions, velocities,
#     spin and r50 are all defined about the halo centre, as in SOAP and the other catalogues.
# --------------------------------------------------------------------------

def snapshot_files(snap_dir, ext4):
    """Snapshot sub-files colibre_<ext4>.<i>.hdf5, as a list ordered by i."""
    pat   = re.compile(r'^colibre_' + ext4 + r'\.(\d+)\.hdf5$')
    found = {int(m.group(1)): os.path.join(snap_dir, f)
             for f in os.listdir(snap_dir) for m in [pat.match(f)] if m}
    if sorted(found) != list(range(len(found))) or len(found) == 0:
        raise FileNotFoundError(f'Missing snapshot sub-files in {snap_dir}: found numbers {sorted(found)}')
    return [found[i] for i in range(len(found))]

def membership_files(run_dir, ext4, n_files, template=None):
    """
    SOAP membership files, one per snapshot sub-file. template may contain {snap} and {i}, e.g.
    /path/membership_{snap}/membership_{snap}.{i}.hdf5; by default the usual places are tried.
    Stops with an error if they are missing: never falls back to unbound particles.
    """
    templates = [template] if template else [
        os.path.join(run_dir, d, 'membership_{snap}', 'membership_{snap}.{i}.hdf5') for d in ('SOAP-HBT', 'SOAP')]
    for t in templates:
        files = [t.replace('{snap}', ext4).replace('{i}', str(i)) for i in range(n_files)]
        if all(os.path.isfile(f) for f in files):
            return files
    raise FileNotFoundError('No complete set of SOAP membership files found. Tried:\n  ' + '\n  '.join(templates) +
                            '\nGive their location with --membership, or use --all-particles (not recommended).')

def read_group_nr(fn):
    # HaloCatalogueIndex of the subhalo each star is bound to (-1 if none). NOT the SOAP row number.
    with h5.File(fn, 'r') as f:
        return f['PartType4/GroupNr_bound'][:].astype(np.int64)

def read_stars(fn, velocities=True):
    """Positions [physical kpc], velocities [km/s] and masses [Msun] of the stars in one sub-file."""
    stars = sw.load(fn).stars
    pos = stars.coordinates ; pos.convert_to_units('kpc') ; pos.convert_to_physical()
    if not velocities:
        return pos.value, None, None
    vel  = stars.velocities ; vel.convert_to_units('km/s')  ; vel.convert_to_physical()
    mass = stars.masses     ; mass.convert_to_units('Msun') ; mass.convert_to_physical()
    return pos.value, vel.value, mass.value

def iterate_galaxies(files, centres, boxsize, Rcut, members=None, cat_index=None, wanted=None):
    """
    Yield (ihalo, pos, vel, mass) once per galaxy with stars within Rcut of its halo centre.
    pos is relative to the halo centre (periodic wrapping applied) [physical kpc]; vel is not shifted.

    files     : snapshot sub-files
    centres   : (N, 3) halo centres [physical kpc]
    boxsize   : (3,) box size [physical kpc]
    members   : membership files matching `files` -> bound stars only; None -> all stars
    cat_index : (N,) InputHalos/HaloCatalogueIndex of the galaxies (needed with members)
    wanted    : indices of the galaxies to return (default: all)
    """
    wanted  = np.arange(len(centres)) if wanted is None else np.asarray(wanted)
    boxsize = np.asarray(boxsize, dtype=float)
    if len(wanted) == 0:
        return

    # --- last sub-file that holds stars of each galaxy: it is complete once that file is read
    last = np.full(len(centres), -1)
    for i, fn in enumerate(files):
        if members is not None:
            last[wanted[np.isin(cat_index[wanted], read_group_nr(members[i]))]] = i
        else:
            tree = PeriodicCKDTree(boxsize, read_stars(fn, velocities=False)[0], leafsize=100)
            for ihalo in wanted:
                if len(tree.query_ball_point(centres[ihalo], Rcut)) > 0:
                    last[ihalo] = i

    waiting = {}
    for i, fn in enumerate(files):
        print('SWIFT file:', fn, flush=True)
        pos, vel, mass = read_stars(fn)
        if members is not None:
            grp = read_group_nr(members[i])
            if len(grp) != len(pos):
                raise ValueError(f'{members[i]} has {len(grp)} stars but {fn} has {len(pos)}')
            order  = np.argsort(grp, kind='stable')
            grp    = grp[order]
            lo, hi = np.searchsorted(grp, cat_index, 'left'), np.searchsorted(grp, cat_index, 'right')
        else:
            tree   = PeriodicCKDTree(boxsize, pos, leafsize=100)

        for ihalo in wanted[last[wanted] >= i]:
            if members is not None:
                idx = order[lo[ihalo]:hi[ihalo]]
            else:
                idx = np.asarray(tree.query_ball_point(centres[ihalo], Rcut), dtype=int)
            if len(idx) > 0:
                d   = pos[idx] - centres[ihalo]
                d  -= boxsize * np.round(d / boxsize)
                s   = np.sum(d*d, axis=1) < Rcut**2
                waiting.setdefault(ihalo, []).append((d[s], vel[idx][s], mass[idx][s]))
            if last[ihalo] == i:
                parts = waiting.pop(ihalo)
                p, v, m = (np.concatenate(x) for x in zip(*parts))
                if len(m) > 0:
                    yield ihalo, p, v, m
        pos = vel = mass = grp = order = tree = None   # free this sub-file before reading the next one
    assert not waiting

def stellar_centre(pos, mass, r50, aperture=1.5, tol=0.005, max_iter=100, max_shift=2.0, n_min=100):
    """
    Centre of the stellar body relative to the halo centre [kpc]: the point that is the centre of mass
    of the stars within aperture*r50 of itself, found by iteration from the halo centre (3D).

    Returns NaNs if the iteration does not converge, runs out of stars, or moves further than
    max_shift*r50 (i.e. towards another object).
    """
    c = np.zeros(3)
    for _ in range(max_iter):
        s = np.sum((pos - c)**2, axis=1) < (aperture * r50)**2
        if s.sum() < n_min:
            break
        new  = np.average(pos[s], axis=0, weights=mass[s])
        step = np.linalg.norm(new - c)
        c    = new
        if np.linalg.norm(c) > max_shift * r50:
            break
        if step < tol * r50:
            return c
    return np.full(3, np.nan)
