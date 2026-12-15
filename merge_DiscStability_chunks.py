"""
Merge the per-chunk Calculate_DiscStability_chunked.py outputs (DiscStability_<snap>_chunk*.hdf5) into one file,
DiscStability_<snap>.hdf5, with galaxies in the full Nstar-selected order (as a single-chunk run).

As merge_Central_chunks.py, but HaloData datasets may be 2D (the prof_* radial profiles, shape (N, N_RBIN)).
Safety design:
  - Chunk files are opened strictly read-only.
  - The merged file is opened with mode 'x' (create, fail if it already exists), so it is never overwritten.
  - Before writing, every expected chunk id (0 .. NChunks-1) must be present with consistent headers, and every galaxy
    (GlobalIndex 0 .. NGalTotal-1) must appear exactly once.

Usage:  python merge_DiscStability_chunks.py --box L200_m6 --snap 127   (--run defaults to THERMAL_AGN_<resolution>)
"""
import os
import re
import glob
import sys
import argparse
import numpy as np
import h5py as h5

BoxDir   = "L200_m6/"
RunDir   = "THERMAL_AGN_m6/"
fname    = "DiscStability_"
BasePath = "/cosma8/data/do019/dc-fros1/Frosst_2026_Outputs/"   # COSMA path
HEADER_COPY = ['Redshift', 'RBinEdges_rhalf', 'OP_Apertures_rhalf', 'CellSizeKpc']


def find_chunk_files(chunk_glob):
    paths = sorted(glob.glob(chunk_glob))
    if not paths:
        sys.exit(f"No chunk files found matching: {chunk_glob}")
    pattern = re.compile(r"_chunk(\d+)\.hdf5$")
    by_id = {}
    for p in paths:
        m = pattern.search(p)
        if not m:
            sys.exit(f"Could not parse a chunk id out of filename: {p}")
        cid = int(m.group(1))
        if cid in by_id:
            sys.exit(f"Duplicate chunk id {cid} found ({by_id[cid]} and {p}) -- refusing to guess which is correct.")
        by_id[cid] = p
    return by_id


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--snap", type=int, required=True)
    parser.add_argument("--box",  type=str, default=None, help=f"volume and resolution, e.g. L025_m7 (default: {BoxDir.rstrip('/')})")
    parser.add_argument("--run",  type=str, default=None, help="run directory (default: THERMAL_AGN_<resolution of --box>)")
    args = parser.parse_args()
    box = BoxDir if args.box is None else args.box.rstrip('/') + '/'
    if args.run is not None:
        run = args.run.rstrip('/') + '/'
    elif args.box is not None:
        run = 'THERMAL_AGN_' + box.rstrip('/').split('_')[-1] + '/'
    else:
        run = RunDir
    print(f'Run: {box}{run}  snapshot {args.snap}')

    ext3       = str(args.snap).zfill(3)
    OutputsDir = BasePath + box + run
    merged_fn  = OutputsDir + fname + ext3 + ".hdf5"
    if os.path.exists(merged_fn):
        sys.exit(f"Merged output already exists: {merged_fn}\nRefusing to overwrite it. Move/rename/delete it yourself first.")
    by_id = find_chunk_files(OutputsDir + fname + ext3 + "_chunk*.hdf5")

    with h5.File(next(iter(by_id.values())), 'r') as f:
        hdr = f['Header']
        n_chunks = int(hdr['NChunks'][()])
        n_gal    = int(hdr['NGalTotal'][()])
        ref      = {k: hdr[k][()] for k in HEADER_COPY}
        hattrs   = dict(hdr.attrs)
        names    = sorted(k for k in f['HaloData'].keys() if k != 'GlobalIndex')

    missing = [c for c in range(n_chunks) if c not in by_id]
    if missing:
        sys.exit(f"Missing chunk file(s) for chunk id(s): {missing}. Found {len(by_id)}/{n_chunks}.")
    extra = [c for c in by_id if c >= n_chunks]
    if extra:
        sys.exit(f"Found chunk id(s) {extra}, but the header says NChunks={n_chunks} -- looks like a different run mixed in.")
    print(f'Found all {n_chunks} chunk files for snapshot {args.snap}. Merging {n_gal} galaxies...')

    halo, seen = {}, np.zeros(n_gal, dtype=int)
    n_skipped = n_included = 0
    for cid in range(n_chunks):
        path = by_id[cid]
        with h5.File(path, 'r') as f:
            hdr = f['Header']
            for key, expected in [('NChunks', n_chunks), ('ChunkId', cid), ('NGalTotal', n_gal)]:
                if int(hdr[key][()]) != expected:
                    sys.exit(f"{path}: header {key}={int(hdr[key][()])}, expected {expected}. Aborting.")
            for k in HEADER_COPY:
                if not np.allclose(hdr[k][()], ref[k]):
                    sys.exit(f"{path}: header {k} differs from the other chunks. Aborting.")
            if sorted(k for k in f['HaloData'].keys() if k != 'GlobalIndex') != names:
                sys.exit(f"{path}: datasets differ from the other chunks. Aborting.")
            n_skipped  += int(hdr['NHalosSkipped'][()])
            n_included += int(hdr['NHalosIncluded'][()])
            gi = f['HaloData']['GlobalIndex'][()]
            seen[gi] += 1
            for name in names:
                arr = f['HaloData'][name][()]
                if name not in halo:
                    fill = np.nan if arr.dtype.kind == 'f' else 0
                    halo[name] = np.full((n_gal,) + arr.shape[1:], fill, dtype=arr.dtype)
                halo[name][gi] = arr
        print(f'  chunk {cid}: {len(gi)} galaxies read from {path}')

    if np.any(seen != 1):
        sys.exit(f"Galaxy coverage problem: {np.sum(seen == 0)} galaxies in no chunk, {np.sum(seen > 1)} in more than one. "
                 f"Aborting -- nothing written.")

    with h5.File(merged_fn, 'x') as out:
        grp0 = out.create_group("Header")
        for k, v in ref.items():
            grp0.create_dataset(k, data=v)
        grp0.create_dataset('NChunksMerged',  data=n_chunks)
        grp0.create_dataset('NGalTotal',      data=n_gal)
        grp0.create_dataset('NHalosSkipped',  data=n_skipped)
        grp0.create_dataset('NHalosIncluded', data=n_included)
        for k, v in hattrs.items():
            grp0.attrs[k] = v
        grp1 = out.create_group("HaloData")
        for name in names:
            grp1.create_dataset(name, data=halo[name])
    print(f'Wrote {merged_fn}: {n_gal} galaxies ({n_included} measured, {n_skipped} skipped at the box edge).')


if __name__ == "__main__":
    main()
