"""SimulatoKit beam names at abTEM's defaults: the table a user of abTEM 1.0.10 reads from `index_diffraction_spots`, with the
higher-order Laue zones under their own hkl (SimulatoKit#147, `BeamIntensities.Naming.smallestExcitationError`).

Writes Tests/SimulatoKitParityTests/Fixtures/beam-naming-pins.json. Each case is a crystal, a zone axis and a beam energy on
the kit's slab (tools/pins/beam-intensities/pins.py), sampled finely enough that the pattern holds the higher-order Laue zone
rings, stored after the whole numbers of periods nearest two thicknesses. `index_diffraction_spots` runs at its defaults but
for the lattice's `centering`: `g_max` the pattern's largest frequency, `sg_max` from `estimate_necessary_excitation_error`
(lambda g_max), no radius. abTEM gives each pixel to the reflection of smallest excitation error (`overlapping_spots_mask`)
and lists the others there with a zero; the fixture holds the reflections that keep their pixel.

One thing of abTEM's is completed. Its hkl grid runs to |h| <= g_max * (the cell's bounding box along x), and so on; the
largest h with |g| <= g_max is g_max |a|, which is more where a is longer than the cell is along x: in a hexagonal cell, or in
one of unequal edges turned to another zone. Such a cell loses beams inside g_max: abTEM 1.0.10 lists 963 of the 2025 of WS2 [100] below. The table is taken twice, as abTEM gives it and with its
`reciprocal_space_gpts` widened to g_max |a_i|, everything after it abTEM's own code. The fixture holds the second. The
generator stops unless the first is a part of it, name for name and value for value, and the two are equal for a cubic cell.

The cell: the slab is the unit mirrored to depth (its first slice is the face nearest the source, and abTEM's beam travels
+z), so the crystal's cell in the simulated box is inv(V) diag(box) diag(1, 1, -1). With the unmirrored cell a pixel of the
first-order ring would be named (h k -l), the reflection on the far side of the Ewald sphere. Si [111] shows which is right
without abTEM's rule: its orders +1 and -1 fall on different pixels, and the generator checks that the ring is bright on
those of order +1 (h u + k v + l w = 1, the zone axis pointing at the source).

Run from the repo root:  .venv/bin/python -I -B tools/pins/beam-naming/pins.py
"""

from __future__ import annotations

import importlib.util
import json
import math
import os
import platform
from unittest import mock

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "..", "..", "Tests", "SimulatoKitParityTests", "Fixtures")

_spec = importlib.util.spec_from_file_location("beam_matrix", os.path.join(HERE, "..", "beam-matrix", "pins.py"))
matrix = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(matrix)
beam = matrix.beam
abtem, ase = beam.abtem, beam.ase

# (structure, zone, energy [eV], sampling [A], thicknesses [nm]); the first is the issue's case.
CASES = [("Si", (0, 0, 1), 200e3, 0.07, (20, 100)),
         ("Si", (1, 1, 1), 200e3, 0.08, (10, 30)),
         ("Si", (1, 1, 0), 80e3, 0.1, (10, 30)),
         ("Fe", (0, 0, 1), 80e3, 0.07, (10, 30)),
         ("Mg", (0, 0, 1), 200e3, 0.08, (10, 30)),
         ("WS2", (1, 0, 0), 80e3, 0.08, (5, 20))]


def index_spots(patterns, cell, centering, energy):
    """abTEM's table at its defaults, without the reflections that lose their pixel: hkl and the intensities per thickness."""
    from abtem.bloch.indexing import _find_projected_pixel_index, overlapping_spots_mask
    from abtem.bloch.utils import excitation_errors, reciprocal_cell
    indexed = patterns.index_diffraction_spots(cell=cell, centering=centering)
    hkl = np.asarray(indexed.miller_indices, dtype=int)
    g = hkl @ reciprocal_cell(cell)
    pixels = _find_projected_pixel_index(g, patterns.array.shape[-2:], patterns.sampling)
    keeps = overlapping_spots_mask(pixels, excitation_errors(g, energy))
    return hkl[keeps], np.asarray(indexed.array)[:, keeps]


def complete_gpts(cell, g_max):
    """The lengths of an hkl grid that holds every |g| <= g_max: |h_i| = |g . a_i| <= g_max |a_i|."""
    return tuple(2 * math.ceil(g_max * length) + 1 for length in np.linalg.norm(np.asarray(cell), axis=1))


def run_case(atoms0, uvw, energy, sampling, targets, centering):
    from abtem.bloch import utils
    _, u = beam.unit_of(atoms0, uvw)
    V = np.array(u["supercell"])
    period = u["box"][2]
    periods = sorted({max(1, round(t * 10 / period)) for t in targets})
    atoms, k, h = beam.slab_atoms(u, max(periods))
    box = atoms.cell.lengths()
    gpts = tuple(2 * math.ceil(L / sampling / 2) for L in box[:2])
    planes = tuple(p * k - 1 for p in periods)
    potential = abtem.Potential(atoms, gpts=gpts, slice_thickness=[h] * (k * max(periods)), projection="infinite",
                                exit_planes=planes)
    waves = abtem.PlaneWave(energy=energy).multislice(potential).compute()
    patterns = waves.diffraction_patterns()
    cell = np.linalg.inv(V.astype(float)) @ np.diag(u["box"]) @ np.diag([1.0, 1.0, -1.0])
    own_hkl, own_values = index_spots(patterns, cell, centering, energy)
    with mock.patch.object(utils, "reciprocal_space_gpts", complete_gpts):
        hkl, values = index_spots(patterns, cell, centering, energy)
    row = {tuple(x): j for j, x in enumerate(hkl.tolist())}
    if not all(tuple(x) in row for x in own_hkl.tolist()) or \
            not np.array_equal(own_values, values[:, [row[tuple(x)] for x in own_hkl.tolist()]]):
        raise SystemExit(f"{uvw}: the completed table does not hold abTEM's own")
    lengths = atoms0.cell.lengths()
    if np.allclose(atoms0.cell.angles(), 90) and np.allclose(lengths, lengths[0]) and len(own_hkl) != len(hkl):
        raise SystemExit(f"{uvw}: abTEM's own table is incomplete for a cubic cell")
    # abTEM puts a reflection beyond the pattern's edge on an edge pixel; none may be among the beams.
    m = hkl @ V.T
    half = np.array(patterns.array.shape[-2:]) // 2
    if np.any(np.abs(m[:, :2]) > half):
        raise SystemExit(f"{uvw}: a reflection outside the pattern holds an edge pixel")
    zone = V[2] // np.gcd.reduce(V[2])
    order = hkl @ zone
    if uvw == (1, 1, 1) and centering == "F":
        full = np.abs(np.fft.fft2(np.asarray(waves.array) / (gpts[0] * gpts[1]))) ** 2
        first = m[order == 1][:, :2]
        plus = full[-1][first[:, 0] % gpts[0], first[:, 1] % gpts[1]].sum()
        minus = full[-1][-first[:, 0] % gpts[0], -first[:, 1] % gpts[1]].sum()
        print(f"  first-order pixels {plus:.3e}, the same inverted {minus:.3e}")
        if not plus > 5 * minus:
            raise SystemExit("the first-order ring is not on the pixels of order +1")
    big = values[-1] > 1e-6
    if not (big & (order != 0)).any():
        raise SystemExit(f"{uvw}: no higher-order beam on the pattern; sample it finer")
    print(f"{atoms0.get_chemical_formula()} {uvw} {energy / 1e3:.0f} kV: V {V.tolist()} gpts {gpts} slices {k * max(periods)}, "
          f"{len(hkl)} beams ({len(own_hkl)} in abTEM's own table), {big.sum()} above 1e-6, {(big & (order != 0)).sum()} of them of higher order")
    return {"zone": list(uvw), "energy": energy, "centering": centering, "supercell": V.tolist(), "periods": periods,
            "slices_per_period": k, "gpts": list(gpts), "hkl": hkl.tolist(), "orders": order.tolist(),
            "listed_by_abtem": len(own_hkl),
            "intensities": values.tolist()}


def main():
    s = matrix.structures()
    names = sorted({c[0] for c in CASES})
    pins = {"generator": "tools/pins/beam-naming/pins.py",
            "versions": {"abtem": abtem.__version__, "ase": ase.__version__, "numpy": np.__version__,
                         "python": platform.python_version()},
            "slice_thickness": beam.SLICE_THICKNESS,
            "structures": {name: {"cell": np.array(s[name].cell).tolist(),
                                  "sites": [[int(z)] + [float(v) for v in f]
                                            for z, f in zip(s[name].numbers, s[name].get_scaled_positions())]}
                           for name in names},
            "cases": [{"structure": name} | run_case(s[name], uvw, energy, sampling, targets, matrix.CENTERING[name])
                      for name, uvw, energy, sampling, targets in CASES]}
    with open(os.path.join(OUT, "beam-naming-pins.json"), "w") as fh:
        json.dump(pins, fh, sort_keys=True)
        fh.write("\n")


if __name__ == "__main__":
    main()
