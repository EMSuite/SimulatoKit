# Parity with abTEM

The coverage table of abTEM 1.0.10 (`References/python/abtem`, git `164e644`): its public classes and functions, their options, read from
the source in `site-packages/abtem` against SimulatoKit. Rewritten for 0.3.0 (the growing phase's kit audit); every row
has one state and one priority.

**Totals (136 rows): 47 present, 44 partial, 45 missing.** By priority: **study** 27 rows (12 present, 8 partial, 7 missing);
**useful** 87 (35, 36, 16); **not planned** 22 (all missing, each with its reason).

States:

- **present**: ported, the same numbers within the tolerance below, pinned by a test.
- **partial**: ported with options missing (named in the row), or ported and not yet pinned (named).
- **missing**: not ported; the row says "planned: <where>" or "not planned: <reason>".

Priority: **study** is needed for the TEM study the kit was built for and the apps that use it (`ROADMAP.md`), **useful**
is worth having, **not planned** has its reason in the row.

Tolerance. abTEM's wheel ships no tests (`tests/` is not in `site-packages`), so its own tolerances cannot be read from
disk. Where upstream states none the bound is `numpy.testing.assert_allclose`'s default for the
dtype: rtol 1e−7 for float64, 1e−6 for float32 (abTEM's complex64 centre of mass is held to 1e−5 of its largest value
because its float32 sum order is its own). The earlier slices pinned abTEM's exit waves and patterns at 1e−10 of the maximum
with `.abTEMFloat32`, and 1e−6 with the default `.exact` parameterisation; those pins are tighter than the default and are
kept. Readers, I/O, indices and metadata are exact.

Execution knobs (dask `lazy`, `max_batch`, `to_cpu`, `url`, `pbar`, `device`) are not counted as missing options; options that
change a result are.

Changes in 0.3.0 (rows marked 0.3.0): any grid length (was f · 2^m, f in 1, 3, 5, 15), `Potential(sampling:)`,
`Grid(…sampling…)`, `GridScan(…sampling…)`, beam tilt on `Waves`, `Probe` and the propagator (CPU and Metal), the centre-of-mass
detector, the Gaussian source size and Poisson noise on a scan.

## Beam, constants and grid

| abTEM | SimulatoKit | State | Priority |
|---|---|---|---|
| `core.energy.energy2wavelength` | `ElectronBeam.wavelength` | **present** (bit-equal on the pins) | useful |
| `core.energy.energy2sigma` | `ElectronBeam.interactionParameter` | **present** (bit-equal on the pins) | useful |
| `core.energy.relativistic_mass_correction` | `ElectronBeam.relativisticMassFactor` | **partial**: ported, no test reads it (σ, pinned, carries the same factor; a pin of its own is missing) | useful |
| `core.energy.energy2mass` | | **missing**: planned: SimulatoCore (`ElectronBeam.mass` = the factor × mₑ) | useful |
| `Accelerator`, `HasAcceleratorMixin` (`energy`, `wavelength`, `sigma`, `lock_energy`, `match`, `check_match`) | `ElectronBeam(energy:)` | **partial**: energy, wavelength and σ; an undefined energy (None), `lock_energy` and `match` not offered; the energy must be finite and positive | useful |
| `core.constants.kappa` | `PhysicalConstants.kappa` | **present** (the same double) | useful |
| `Grid`, `HasGrid2DMixin` (`extent`, `gpts`, `sampling`, `reciprocal_space_sampling`, `endpoint`) | `Grid(nx:ny:extentX:extentY:)`, `Grid(extentX:extentY:samplingX:samplingY:)`, `.samplingX`/`Y`, `.reciprocalSamplingX`/`Y`, `.matches(_:)` | **partial**: any gpts ≥ 2 on both backends (0.3.0; vDSP where it has a length, a Stockham mixed-radix FFT for other lengths whose prime factors are 2, 3, 5 and 7, Bluestein otherwise; pinned 90 x 75 against abTEM; the mixed-radix path within 4e−16 of the largest term of NumPy `fft2` at 250² and 500², checked against a direct DFT); `sampling=` gives ⌈extent / sampling⌉ points as abTEM; two dimensions, endpoint False only; the reciprocal sampling is abTEM's expression (bit-equal) | study |
| `core.grid.spatial_frequencies`, NumPy `fftfreq` | `Grid.fftfreq`, `.frequenciesX`/`Y` | **present** (exact today, `SimulatoCoreTests`) | useful |
| `BaseWaves.angular_sampling`, `.cutoff_angles`, `.antialias_cutoff_gpts`, `.antialias_valid_gpts`, `.rectangle_cutoff_angles`, `.full_cutoff_angles`, `.cutoff_frequencies` | `DiffractionIntensity.angularSampling`, `.cutoffAngles`, `Antialias.cutoffAngles(on:wavelength:)`, `Antialias.cutoffPatternSize(on:)` | **partial**: angular sampling, cutoff angles (pinned inline on four rounded grids, `tools/pins/simulation-plan/pins.py`) and the odd cutoff size; the valid size only inside `PixelatedDetector(.valid)`; the rectangle and full cutoff angles and the cutoff frequencies not offered | useful |
| `abtem.config` (dask, device, precision, antialias settings), `abtem.axes` (axis metadata) | | **missing**: not planned: global configuration and ensemble-axis metadata belong to abTEM's lazy array objects; the kit takes explicit arguments | not planned |
| `abtem.distributions` (parameter distributions for ensembles) | | **missing**: not planned: a caller loops over a parameter and averages (focal series, tilt series) | not planned |

## Potentials and slicing

| abTEM | SimulatoKit | State | Priority |
|---|---|---|---|
| `Potential(atoms, gpts, slice_thickness, parametrization="lobato" or "kirkland", projection="infinite")`, the lazy potential, and its `device` | `Potential(structure:nx:ny:sliceThickness:parameterization:)`, `.build() -> ProjectedPotential` | **present**: the grid, the slice thicknesses, the wrapped atoms with their slice and the parameterisation, without the arrays; `build()` equals the former eager construction (asserted exactly today); on `.metal` the potential is built on the GPU (V within 1e−5 × max V of the CPU's) | useful |
| `ase.Atoms` as the atoms argument (cell, positions, numbers, `pbc`) | `AtomicStructure(box:atoms:)`, `.repeated(_:_:_:)` | **partial**: orthogonal (diagonal) boxes, atomic number and Cartesian position only; periodic on all axes (abTEM honours ASE's `pbc`); repeats in ASE's order; no ASE or CIF reader in the library; a local type on purpose (the kit stays standalone, `docs/adr/0001-standalone-structure-types.md`) | useful |
| `Potential(slice_thickness=float or sequence)`, `SliceIndexedAtoms` | `sliceThickness:`, `sliceThicknesses:`, `Slicing.thicknesses`, `.validated`, `.wrapped`, `.sliceIndices` | **present**: ⌈Lz / s⌉ equal slices, or a list that must sum to Lz (NumPy `isclose`), periodic wrap, top-face rule; no default of 1 Å (the thickness is required); an atom in the gap of a short slice list is kept, abTEM drops it | useful |
| `Potential(sampling=)` | `Potential(structure:sampling:sliceThickness:)` (one value or an (x, y) pair) | **present**: ⌈box / sampling⌉ points per axis, pinned against abTEM's gpts on six samplings (0.3.0) | study |
| `Potential(exit_planes=)` | `ExitPlanes` on `Multislice.run` | **present**: `.every(m)` includes the entrance plane as abTEM does; `.afterSlices` always adds the last slice, abTEM's tuple does not | useful |
| `Potential(projection="finite")` (`QuadratureProjectionIntegrals`), `SlicedAtoms(xy_padding, z_padding)` | | **missing**: planned: SimulatoMultislice (finite projections for thick slices) | study |
| `Potential(periodic=False)` (cut cell with margins) | | **missing**: planned: SimulatoMultislice | study |
| `Potential(plane, origin, box)` (rotated and cut cells, `orthogonalize_cell`) | | **missing**: the kit turns and cuts the crystal before the potential (`SlabBuilder`, the row of `orthogonalize_cell` below); `Potential` takes the orthogonal box it gives (`plane="xy"`, `origin` 0 and the box's own extent) | study |
| `Potential(integrator=)`, `ScatteringFactorProjectionIntegrals`, `GaussianProjectionIntegrals`, `ProjectionIntegralTable` | | **missing**: not planned: the infinite scattering-factor projection is the only integrator | not planned |
| `Potential.build(first_slice, last_slice, max_batch, lazy)`, `.generate_slices`, iteration | `Potential.build()` | **partial**: the whole potential only; `first_slice`, `last_slice`, `max_batch`, `lazy` (dask) and slice generation not offered | useful |
| `PotentialArray(array, slice_thickness, extent, sampling, exit_planes)` (the eager potential) | `ProjectedPotential` (`grid`, `slices`, `sliceOfAtom`, `init(grid:slices:)`) | **partial**: built by `Potential.build()`, or from outside with `PotentialSlice(thickness:values:)` and `init(grid:slices:)` (the planted potential of the project and tile pins); no ensemble axes or stored exit planes | study |
| `PotentialArray.num_slices`, `.slice_thickness`, `.thickness`, `.slice_limits`, `.extent`, `.sampling` | `ProjectedPotential.slices.count`, `PotentialSlice.thickness`, `.thickness`, `.grid` | **partial**: `slice_limits` not offered | useful |
| `PotentialArray.transmission_function(energy)` | `Multislice.transmissionFunctions(_:beam:)` | **present**: the bandlimited t = IFFT(FFT(exp(iσV)) · A) | useful |
| `TransmissionFunction.transmit(waves, conjugate)` | | **missing**: planned: SimulatoMultislice (the transmission step on its own; it runs inside `Multislice.run`) | useful |
| `PotentialArray.project()`, `Potential.project()`, `.to_images()` | `ProjectedPotential.project()`, `Potential.project()` (a `RealField`) | **partial**: `project` pinned at rtol 1e−7 on a planted potential and a built aluminium potential (`tools/pins/potential-project-tile/pins.py`, held inline); `to_images` not offered (the slices are `slices[j].values`) | study |
| `PotentialArray.tile`, `CrystalPotential` (tiled potentials) | `ProjectedPotential.tiled(repetitionsX:repetitionsY:repetitionsZ:)` | **partial**: `tile` with two or three repetitions present (shape, extent, sampling and thicknesses exact, values pinned at rtol 1e−7 on three tilings of the planted potential (`tools/pins/potential-project-tile/pins.py`); the result carries no `sliceOfAtom`); `CrystalPotential` (a unit potential repeated, with frozen phonons per cell) missing: its API is undecided (#7) | study |
| `PotentialArray.depth_profile`, `.show`, `.show_depth_profile` | | **missing**: not planned: plotting (the kits have no UI) | not planned |
| `crystal_slice_thicknesses(atoms, tolerance)` | `Slicing.crystalSliceThicknesses(_:tolerance:)` | **present**: bins of ⌊z / tolerance⌋ with 0 and the depth added, the differences of the bin centres; pinned at rtol 1e−7 on planted cells and aluminium (`tools/pins/crystal-slices/pins.py`, held inline); refuses where abTEM's assertion fails (the thicknesses must sum to the depth), and also an empty result, which abTEM returns for a box under 1e−8 Å; a structure with no atoms slices the empty box (abTEM fails on it) | study |
| `ChargeDensityPotential`, `GPAWPotential` | | **missing**: not planned: needs DFT inputs; outside the common use of the kit | not planned |
| `orthogonalize_cell(max_repetitions)` with `best_orthogonal_cell` and `decompose_affine_transform`; `standardize_cell`, the helpers of `atoms.py` (`rotate_atoms`, `cut_cell`, `pad_atoms`, `shrink_cell`, ...) | `CrystalCell(a:b:c:sites:)`, `CrystalCell(a:b:c:alpha:beta:gamma:sites:)` (ASE 3.29.0 `cellpar_to_cell`), `SlabBuilder.orthogonalUnit(of:zoneAxis:maximumRepetitions:)`, `.orthogonalUnit(of:zoneAxis:maximumStrain:)`, `.slab(of:zoneAxis:lateralSize:thickness:sliceThickness:maximumStrain:maximumAtomCount:)` | **partial** (0.6.0): the orthogonal unit (box, supercell matrix, atoms, scale and shear of the affine transform) pinned against `orthogonalize_cell` after the kit's own turn to the zone axis (`tools/pins/slab/pins.py`) on Al, Si and Cu [001], [110], [111], [112]; Fe [001], [111]; Mg [0001], [2 −1 −1 0], [101]; SrTiO₃ [001], [110]; β″ (Andersen et al., Acta Mater. 46 (1998) 3283) [010], [100]: box, scale and shear at rtol 1e−7, matrix and atom count exact, atoms as periodic sets at rtol 1e−7 and atol 1e−9 Å; the exit wave of the built Si [110] slab at the multislice pin (1e−10 of the maximum with `.abTEMFloat32`, 1e−6 with `.exact`). Method: abTEM's (Madsen and Susi, Open Res. Europe 1 (2021) 24) with ASE's cut (Larsen et al., J. Phys.: Condens. Matter 29 (2017) 273002) taken by exact lattice arithmetic (Known limits). The `plane` option on an atom model (next row); `origin`, `box`, `standardize_cell` and the other helpers not offered; partly occupied sites refused unless `allowsPartialOccupancy` is set, then carried on every atom for the occupancy draw | study |
| `orthogonalize_cell(atoms, plane="xy" / "yz" / "zx")` on an atom model; ASE 3.29.0 `Atoms.center(vacuum, axis)` | `CrystalCell(cellRows:atomicNumbers:positions:occupancies:)`, `CrystalCell.padded(atomicNumbers:positions:box:vacuum:axes:occupancies:)`, `SlabBuilder.orthogonalUnit(ofModel:beamAlong:maximumStrain:)` with `SlabBuilder.BeamAxis` (`.x`, `.y`, `.z`), and its slab `SlabBuilder.slab(ofModel:beamAlong:lateralSize:thickness:sliceThickness:maximumStrain:maximumAtomCount:)` (the crystal slab's repeats, slices and z shift on the model's unit; one period along the beam unless a thickness is given, so a padded model is never stacked) | **present**: a specimen from an atom model (plain data: atomic numbers, Cartesian positions, the cell's rows; DiffractoKit's `AtomModel` reads the files). The beam along x, y or z is abTEM's plane "yz", "zx" or "xy", a cyclic permutation of the axes, then the orthogonal unit with the strain ladder. Pinned (`tools/pins/atom-models/pins.py`, ASE-built models): Al with a vacancy (143 atoms) and a Σ5 (310) [001] bicrystal (152 atoms) pass through unchanged (rtol 1e−7, atol 1e−9 Å) and their exit waves equal abTEM's within 1e−10 of the maximum (abTEM's float32 π); a 2 x 3 x 4 Al model with the beam along x, y and z equals `orthogonalize_cell(plane=)` (box at rtol 1e−7, atoms as sets within 1e−6 Å, exit wave within 1e−10); `center(vacuum=)` on a model without a cell and on two and one axes of a rectangular cell within 1e−12. Known limits: padding takes no cell or a rectangular one along x, y and z (ASE's oblique `center` not offered); for a non-rectangular cell with the beam along x or y abTEM also runs `standardize_cell`, which may turn the cell about the beam and refuses ("no vertical lattice vector") unless exactly one cell vector lies along the beam after the permutation; the kit neither turns nor refuses it and cuts the cell anyway (pinned on rectangular cells only); the periodic flags are not read (the multislice is periodic) | useful |

## Parametrizations

| abTEM | SimulatoKit | State | Priority |
|---|---|---|---|
| `LobatoParametrization` (`projected_scattering_factor`, `scaled_parameters`) | `LobatoParameterization` (`projectedScatteringFactor(atomicNumber:k2:)`, static `scaledParameters(atomicNumber:)`, `parameters(atomicNumber:)`, `supports(atomicNumber:)`) | **partial**: neutral atoms (`charge` not offered), Z = 1 to 103, the shipped table only (`parameters=` custom JSON and `sigmas=` not offered); `.abTEMFloat32` bit-close, `.exact` (the default) registered at 1e−7 | useful |
| `LobatoParametrization.potential`, `.projected_potential`, `.scattering_factor`, `.charge`, `.x_ray_scattering_factor`, `.finite_projected_potential`, `.line_profiles` | | **missing**: planned: SimulatoMultislice (the closed forms; `projected_potential` is the far-field truth's reference in the tests, evaluated in Python) | useful |
| `KirklandParametrization` (`projected_scattering_factor`, `scaled_parameters`), `Potential(parametrization="kirkland")` | `KirklandParameterization` (`projectedScatteringFactor(atomicNumber:k2:)`, static `scaledParameters(atomicNumber:)`, `parameters(atomicNumber:)`, `supports(atomicNumber:)`), `Parameterization.kirkland` on `Potential`, `ProjectedPotential` and `FrozenPhonons` | **partial**: Kirkland (2010) Appendix C, as abTEM ships it; neutral atoms, Z = 1 to 103, the shipped table only (`parameters=`, `sigmas=` and `fit` not offered), the infinite projection only (`potential`, `projected_potential`, `scattering_factor` not offered). Pinned (`tools/pins/kirkland/pins.py`): f(k²) and the scaled parameters for every Z within 1e−14 under both π choices; one O, Al, Si, Ti and Sr atom's projected potential within 1e−11 of its maximum; the Si [110] slab's exit wave (200 kV, 80 slices) within 1e−10 with `.abTEMFloat32`, 1e−6 with `.exact`; on `.metal` the potential within 1e−5 × max V of the CPU's | useful |
| `PengParametrization`, `EwaldParametrization` | | **missing**: planned: SimulatoMultislice | study |
| `Parametrization.sigmas`, `sigma_to_B`, `B_to_sigma`, `validate_sigmas` (Debye–Waller tables) | | **missing**: planned: SimulatoMultislice (σ is given by the caller per element today) | study |
| `Parametrization(parameters)`, `.to_json`, `.from_json`, `.fit` | | **missing**: not planned: custom tables and fitting are research tools | not planned |

## Waves and multislice

| abTEM | SimulatoKit | State | Priority |
|---|---|---|---|
| `PlaneWave(energy, extent, gpts, sampling, normalize=False, device)`, `.build()` | `Waves.planeWave(beam:grid:tilt:)` | **partial**: `normalize=True` not offered; the grid is given as gpts and extent (or built from a sampling by `Grid`); the backend is chosen at `Multislice.run` | useful |
| `PlaneWave(tilt=)`, `Probe(tilt=)`, `Waves.base_tilt` | `Waves.planeWave(beam:grid:tilt:)`, `Probe(…tilt:)`, `Waves.tilt` [mrad] | **present**: as abTEM the tilt is metadata that enters the Fresnel propagator, e^{−2πi (kx tan tx + ky tan ty) Δz}; exit waves keep it, and so does a wave through a CTF (0.6.0); pinned on a 90 x 75 grid (plane wave and probe), CPU and Metal; a `.metal` batch must share one tilt (0.3.0), and a batch on either backend one energy (0.6.0, `mixedEnergies`). Tilt ensembles (distributions of tilts) not offered | study |
| `Waves(array, energy, extent, sampling, reciprocal_space, ensemble_axes_metadata, metadata)` | `Waves(field:grid:beam:normalization:tilt:)` | **partial**: one two-dimensional wave in real space with its tilt; no ensemble axes, reciprocal-space storage or other metadata; `normalization` is `.values` or `.reciprocalSpace` | useful |
| `Probe(semiangle_cutoff, energy, extent, gpts, sampling, soft=True, aperture, aberrations)` | `Probe(beam:grid:aperture:aberrations:tilt:)` | **partial**: `tilt` offered (0.3.0); no `scan_positions`, `metadata`, distributions of parameters, or aberration coefficients as keywords (set on `Aberrations`); a probe is rebuilt to change a parameter | useful |
| `Probe.build(scan=)` | `Probe.build(at:)` | **partial**: one position per call (a scan: `STEM.scan`); `scan=` as a grid of positions not offered | useful |
| `Probe.scan(potential, scan, detectors)`, `Probe.multislice(potential, scan, detectors)` | `STEM.scan(probe:potentials:scan:detectors:backend:)` | **present**: positions bit-equal, detectors averaged over the potentials; `max_batch` is chosen inside (`.cpu`: one position per thread, `.metal`: `metalBatchBytes` of waves), `lazy` not offered | useful |
| `Waves.multislice(potential, detectors)`, `PlaneWave.multislice(...)` | `Multislice.run(_:through:exitPlanes:backend:)` | **partial**: waves in, waves at the exit planes out; no `detectors=` (apply a `Detector` to `DiffractionIntensity(exit)`, as `STEM.scan` does per position); a `WavesDetector` over a scan is `STEM.scan(... detector:)` | useful |
| `fft_interpolate(array, new_shape)` for waves | `Waves.resampled(rows:columns:memoryLimit:)` | **present**: crop or pad in Fourier space, `normalization="values"`; the 2D case only; pinned through the WavesDetector rows | study |
| `multislice_and_detect(waves, potential, algorithm=FourierMultislice(order=1))` | `Multislice.run(_:through:exitPlanes:backend:)` | **present**: `.cpu` float64 and `.metal` float32 (Backends) | useful |
| `FourierMultislice(order=2)`, `conjugate`, `transpose` | | **missing**: planned: SimulatoMultislice | useful |
| `RealSpaceMultislice` (finite differences, backscattering) | | **missing**: not planned for now (a research option) | not planned |
| `FresnelPropagator.get_array(waves, thickness, order=1)` | `Multislice.propagator(grid:beam:thickness:tilt:)` | **present**: order 1, bandlimited, with the beam tilt (0.3.0); pinned through the exit waves | useful |
| `FresnelPropagator.propagate(waves, thickness, in_place, order)` | | **missing**: planned: SimulatoMultislice (free propagation of a wave over Δz; order 2 with `FourierMultislice(order=2)`) | useful |
| `AntialiasAperture`, `antialias_aperture(gpts, sampling)`, `bandlimit` | `Antialias.aperture(on:)`, `.cutoff`, `.taper` | **present**: abTEM's defaults 0.6666666 and 0.01 (not configurable) | useful |
| `Waves.intensity()` | `Waves.intensity()` | **present** | useful |
| `Waves.diffraction_patterns(max_angle="cutoff" or "full", fftshift=True)` | `Waves.diffractionPattern(maxAngle:)` | **partial**: `"valid"`, a numeric angle, `block_direct`, `return_complex`, `renormalize=False`, `fftshift=False` and `parity` other than "odd" not offered | useful |
| `Waves.phase()`, `.real()`, `.imag()`, `.to_images()` | `ComplexField.real`, `.imaginary`, `.squaredMagnitude()` | **partial**: raw arrays; no phase helper and no image-returning methods | useful |
| `Waves.apply_ctf(ctf)` (HRTEM image formation) | `Waves.applying(_:)` | **present**: keeps the wave's tilt, as abTEM keeps `base_tilt` (0.6.0); the `**kwargs` shorthand that builds a CTF is not offered | useful |
| `Waves.apply_ctf(CTF(defocus=…)).intensity()` over a defocus list and exit planes, `Images.tile` | `ContrastTransferFunction.images(of:defocus:tile:)` | **present**: an HRTEM series from stored exit waves (#88): each wave transformed once, each image equal to `applying` then `intensity()` bit for bit; pinned on SrTiO₃ [001] (four exit planes, four defocus values, one series tiled 2 x 3) at the image bound (1e−10 with `.abTEMFloat32`, 1e−6 with `.exact`); on `.metal` (#89) the products, inverse transforms and intensities run in float32, within `MetalAccuracy.registered.intensity` of `.cpu` (tested over several batches) | useful |
| `Waves.normalize`, `.tile`, `.downsample`, `.convolve`, `.phase_shift`, `.ensure_reciprocal_space`, `.ensure_real_space` | | **missing**: planned as needed: SimulatoCore | useful |
| `Waves.scan`, `.depth_profile`, `.show_depth_profile`, `.show`, `Probe.profiles`, `.ctf`, `.show` | | **missing**: not planned: plotting and lazy-array helpers | not planned |
| `Waves.transition_potential_multislice`, `Probe.transition_potential_scan` | | **missing**: not planned: inelastic scattering (see Other abTEM capabilities) | not planned |

## Probe and transfer

| abTEM | SimulatoKit | State | Priority |
|---|---|---|---|
| `Aperture(semiangle_cutoff, soft=True)`, `soft_aperture`, `hard_aperture` | `Aperture(semiangleCutoff:soft:)`, `.values(on:wavelength:)` | **present** | useful |
| `Aberrations` coefficients C10 to C56 and φ (25 symbols), χ(α, φ) | `Aberrations` (`C10` ... `phi56`), `.chi(alpha:phi:wavelength:)` | **present**: orders 1 to 5 | useful |
| `Aberrations` aliases: `defocus` = −C10, `Cs` = C30, and 23 more (`C5`, `astigmatism`, `astigmatism_angle`, `coma`, `trefoil`, `quadrafoil`, `pentafoil`, `hexafoil`, `astigmatism3`, `astigmatism5`, `coma4`, `trefoil4`, `quadrafoil5` and their `_angle`) | `Aberrations.defocus`, `.Cs` | **partial**: `defocus` and `Cs` only; the other 23 by symbol | useful |
| `Aberrations(aberration_coefficients=dict, **kwargs)`, `set_aberrations`, `.aberration_coefficients` | | **missing**: not planned: the coefficients are stored properties, set directly | not planned |
| `CTF(semiangle_cutoff, soft, focal_spread, angular_spread, aberration_coefficients, energy, extent, gpts, sampling, flip_phase, wiener_snr)` | `ContrastTransferFunction(aberrations:semiangleCutoff:softAperture:focalSpread:angularSpread:)`, `.kernel(on:wavelength:)` | **partial**: `flip_phase` and `wiener_snr` not offered; energy and grid are given at `kernel(on:wavelength:)`, not stored; negative spreads refused (abTEM overflows) | useful |
| `SpatialEnvelope(angular_spread, aberration_coefficients)`, `TemporalEnvelope(focal_spread)` (partial coherence) | `ContrastTransferFunction.spatialEnvelope`, `.temporalEnvelope` | **present**: values at (α, φ) and inside the kernel; the quasi-coherent approximation, as abTEM | useful |
| `transfer.scherzer_defocus`, `point_resolution`, `nyquist_sampling` (functions) | `ContrastTransferFunction.scherzerDefocus`, `.pointResolution`, `.nyquistSampling` | **present** | useful |
| `CTF.scherzer_defocus`, `.point_resolution`, `.crossover_angle` (from the CTF's own Cs and energy) | `ContrastTransferFunction.scherzerDefocus(energy:)`, `.pointResolution(energy:)`, `.crossoverAngle(energy:)` | **present** (#102): Cs = 0 refused by Scherzer defocus as abTEM, and by the crossover angle (abTEM divides by zero); pinned on four Cs and three energies at 1e−14 | useful |
| `BaseAperture.nyquist_sampling` (instance form) | | **missing**: planned: SimulatoProbe (the static takes the cutoff and energy) | useful |
| `CTF.profiles(gpts, max_angle, phi)` | `ContrastTransferFunction.profiles(energy:points:maxAngle:phi:)` → `TransferFunctionProfiles` | **present** (#102): the phase term −sin χ, the spatial and temporal envelopes and the aperture where set, and their product; abTEM 1.0.10's code defaults (1000 points, 50 mrad without an aperture, 1.6 × the cutoff with one; its docstring says 1.5), a hard aperture edge as abTEM's profiles have no grid; pinned on four CTFs (Cs only, Scherzer with aperture and focal spread, both envelopes with C50, astigmatism and trefoil at φ = 0.7) at 1e−12 of the largest value, the aperture exact | useful |
| `CTF.to_point_spread_functions`, `.to_diffraction_patterns` | | **missing**: planned: SimulatoProbe | useful |
| `CTF.show`, `BaseTransferFunction.show` | | **missing**: not planned: plotting | not planned |
| `Bullseye`, `Vortex`, `AnnularAperture`, `Zernike`, `RadialPhasePlate` | | **missing**: planned as needed: SimulatoProbe | useful |
| `transfer.polar2cartesian`, `cartesian2polar` | | **missing**: planned: SimulatoProbe | useful |

## Frozen phonons

| abTEM | SimulatoKit | State | Priority |
|---|---|---|---|
| `FrozenPhonons(atoms, num_configs, sigmas, directions, ensemble_mean, seed)` | `FrozenPhonons(structure:sigmas:configurations:seed:directions:)`, `FrozenPhonons(structure:siteSigmas:configurations:seed:directions:)`, `FrozenPhonons(structure:displacements:)` | **partial**: see the six rows below | useful |
| `sigmas` | `sigmas: [Int: Double]` (Å, per atomic number), `siteSigmas: [Double]` (Å, one per atom, in atom order), `FrozenPhonons.siteSigmas(of:sigmas:)` | **partial**: σ is the standard deviation per axis, as abTEM's (Einstein model, Debye–Waller B = 8π²σ²). Per element: a σ for every element of the structure, as abTEM requires; it resolves to σ per atom and draws the same ensemble as the per-site form to the last bit. Per site (abTEM's list or array of one σ per atom): pinned (`tools/pins/thermal-sites/pins.py`) on Si (2 x 2 x 1 cubic cells, eight different σ per cell) and SrTiO₃ (2 x 2 x 2, three O sites and one Sr with their own σ), each also per element, two configurations: abTEM's displacements given reproduce its displaced positions to the last bit and every slice of every configuration's potential within 1e−11 of its maximum (abTEM's float32 π, the F1 bound); σ per atom from σ per element equals abTEM's `validate_sigmas` exactly; the kit's generator passes a KS test per site (α = 0.001, 6000 draws per site) and rejects another site's σ. A scalar for all atoms, symbols as keys and anisotropic σ (a 3-vector, per element or per atom) not offered | useful |
| `abtem.atoms.sigma_to_B`, `B_to_sigma` | `FrozenPhonons.bFactor(sigma:)`, `FrozenPhonons.sigma(bFactor:)` | **present**: B = 8π²σ² with σ per axis and back, abTEM's arithmetic (`8 * np.pi**2`); pinned against abTEM on 11 values each at rtol 1e−7 (`tools/pins/thermal-sites/pins.py`); a negative B gives NaN, as abTEM's; scalars only (abTEM's broadcast over arrays and 3-vectors: map over the values) | useful |
| `num_configs` | `configurations:`, `FrozenPhonons.count` | **present** | useful |
| `seed` | `seed: UInt64`, `FrozenPhonons.configurationSeed(_:_:)` | **partial**: abTEM's displacements reproduced only when given (`displacements:`, bit-equal); NumPy's PCG64 normals are not ported, the kit's generator (`GaussianGenerator`: SplitMix64, xoshiro256**, Box–Muller) agrees in distribution (KS tests); a seed is required (no None) | useful |
| `directions="xyz"` | `FrozenPhonons.Directions` (`.x`, `.y`, `.z`, `.all`) | **present** | useful |
| `ensemble_mean=True` | averaging inside `STEM.scan` | **partial**: the mean only; `ensemble_mean=False` (one measurement per configuration) not offered: planned: SimulatoDetector (a caller can scan each potential alone) | useful |
| `FrozenPhonons.atoms`, `.randomize`, `.num_configs`, `Potential(frozen_phonons)` | `FrozenPhonons.configuration(_:)`, `.displacements`, `.potentials(nx:ny:sliceThickness:parameterization:)` (lazy: `lazyPotentials`) | **present**: one potential per configuration, averaged by `STEM.scan` | useful |
| (none: abTEM has no partial occupancy) | `AtomicStructure.Atom.occupancy`, `OccupancyDraw(structure:)` (`.sites`, `.kept(seed:configuration:)`), `FrozenPhonons.occupancy`, `.occupancySeed`, `SlabBuilder.slab(…allowsPartialOccupancy:)` | **present** (kit's own): partly occupied sites drawn per configuration. Atoms within 1e−4 Å share a site (their occupancies add up to at most 1); each configuration keeps at most one atom per site, atom i with probability equal to its occupancy (one uniform per site from the kit's generator, seeded by `configurationSeed(seed ^ salt, c)`), so the displacements of a seed are the same with or without partial occupancy. Reference: the closed form (the projected potential is linear in the atoms, so the mean over configurations is the occupancy-weighted potential Σ occᵢ Vᵢ, the virtual-crystal average; Kirkland, Advanced Computing in Electron Microscopy, 3rd ed. (2020), §6.7 on random occupancy): the mean over 2000 draws within three standard errors at every pixel; the draw masks pinned against an independent Python port of the generator (`tools/pins/occupancy/draw.py`); one atom per shared site and each atom's frequency within four binomial standard errors over 4000 draws. A potential refuses a partly occupied atom (`partlyOccupiedAtom`): it takes the atoms of one drawn configuration | useful |
| `FrozenPhonons.to_atoms_ensemble`, `AtomsEnsemble(trajectory)`, `DummyFrozenPhonons` | | **missing**: planned: SimulatoMultislice (a trajectory of structures, for example from molecular dynamics) | useful |

## Scans

| abTEM | SimulatoKit | State | Priority |
|---|---|---|---|
| `GridScan(start, end, gpts, endpoint=False)` | `GridScan(start:end:nx:ny:endpoint:)`, `.positions`, `GridScan.linspace` | **present**: positions bit-equal to abTEM's (NumPy's `linspace`, x the first index); a scan of extent ≤ 0 on both axes refused, as abTEM | useful |
| `GridScan(endpoint=True)` | `endpoint: true` | **partial**: implemented as `linspace(endpoint: true)`; the pins use `endpoint=False`, so it is not pinned against abTEM | study |
| `GridScan(sampling=)` | `GridScan(start:end:samplingX:samplingY:endpoint:)` | **present**: ⌈extent / sampling⌉ points, pinned on three scans against abTEM (0.3.0); abTEM's default sampling from the probe's Nyquist (`_validate_scan_sampling`) not offered | study |
| `GridScan(potential=, fractional=, end=None)` (extent from the potential, fractional coordinates, `Atom` start and end) | | **missing**: planned: SimulatoProbe (`start` and `end` are required, in Å) | study |
| `LineScan(start, end, gpts, sampling, endpoint=True, fractional, potential)`, `.at_position`, `.add_margin` | `LineScan(start:end:gpts:sampling:endpoint:fractional:extent:)`, `.addingMargin`, `LineScan.atPosition`, `.positions`, `.shape` | **present**: pinned on 13 lines against abTEM (positions bit-equal, the end points to the last bit after a margin); a sampling wins over gpts and a margin recomputes the count end by end, as abTEM's setters do; `end` and one of `gpts`/`sampling` are required (abTEM's `end=None` and `match_probe` defaults not offered); `potential=` is the extent `extent:`; `STEM.scan` over a line: 5e-15 of the ADF with abTEM's float32 π, 1.1e-7 with the exact π, `.metal` 1.5e-6 of `.cpu` | study |
| `CustomScan(positions)` | | **missing**: planned: SimulatoProbe (`Probe.build(at:)` takes any position today; `STEM.scan` takes a `GridScan`) | study |
| `BaseScan.get_positions`, `.limits`, `.num_positions`, `.shape` | `GridScan.positions`, `.nx`, `.ny`, `LineScan.positions`, `.gpts`, `ScanPattern.shape` | **partial**: positions and the shape; `limits` not offered | useful |
| `GridScan.add_to_plot`, `LineScan.add_to_plot` | | **missing**: not planned: plotting | not planned |

## Detectors

| abTEM | SimulatoKit | State | Priority |
|---|---|---|---|
| `AnnularDetector(inner, outer, offset)` | `AnnularDetector(inner:outer:)` | **partial**: `offset` not offered; a negative inner is refused (abTEM squares it); `to_cpu`, `url` do not apply | useful |
| `PixelatedDetector(max_angle, resample, reciprocal_space)` | `PixelatedDetector(maxAngle:)` | **partial**: "cutoff", "valid", "full"; numeric angles, `resample` and real-space detection not offered | useful |
| `SegmentedDetector(nbins_radial, nbins_azimuthal, inner, outer, rotation, offset)` | `SegmentedDetector(radialBins:azimuthalBins:inner:outer:rotation:)` | **partial**: summed in float64 where abTEM sums in float32; inner = outer refused; `offset` not offered | useful |
| `FlexibleAnnularDetector(step_size, inner, outer)` | `FlexibleAnnularDetector(step:inner:outer:)`, `.segmented(for:beam:)` with `ScanMeasurement.integrateRadial(inner:outer:detector:)` | **present**: radial bins of `step` mrad, ⌊outer − inner⌋ / step of them spanning inner to outer (abTEM's count), one azimuthal bin; value shape `[bins, 1]`; `outer` nil is min(cutoff angles), not floored (abTEM's polar detectors; `AnnularDetector` floors it); a given outer beyond the pattern is refused, as `AnnularDetector`'s. Bins are `step` wide only when (outer − inner) / step is whole, otherwise (outer − inner) / bins wide: abTEM still labels them and integrates by `step`, the kit's `integrateRadial` by the true width (known limit; a whole outer keeps both the same). Pinned (`tools/pins/flexible-annular/pins.py`): a 20 mrad probe at 200 kV over 4 x 4 positions of Si [110] (0 to 120 mrad) and SrTiO₃ [001] (0 to 120 and 30 to 90 mrad), 1 mrad bins, within 3e−7 of the largest bin (abTEM returns the bins as float32 in float64 mode; the bound is float32 rounding); the bins summed between two edges equal the kit's `AnnularDetector` within 1e−12 at every position (the whole range and a band 10 mrad inside it); `.metal` within 2e−4 of the CPU's (the STEM detector tolerance). Method: Madsen and Susi, Open Res. Europe 1 (2021) 24 | useful |
| `WavesDetector(gpts)` | `WavesDetector(rows:columns:)`, `STEM.scan(probe:potentials:scan:detector:)` returning `ScanWaves` | **present**: the exit wave per position, `gpts` as a Fourier crop or pad; pinned at 1.8e-15 of the maximum on a 3 x 2 scan, six `gpts` (crop, pad, mixed, odd, even), `.metal` at 3.6e-7 against `.cpu`; frozen phonons through `STEM.scanFrozenPhonons`, one `ScanWaves` per configuration (abTEM keeps the configuration axis for waves; `STEM.scan` refuses a list), each equal to its single-potential scan bit for bit; refuses above `memoryLimit` (default half of the physical memory), counted over all configurations; `to_cpu`, `url` do not apply | study |
| `BaseDetector.detect(waves)`, `.angular_limits` | `Detector.detect(_:)` on a `DiffractionIntensity`, `.shape(for:beam:)` | **present** | useful |
| `AnnularDetector.get_detector_region`, `get_detector_regions`, `.show` | | **missing**: not planned: plotting | not planned |

## Measurements

| abTEM | SimulatoKit | State | Priority |
|---|---|---|---|
| `Images(array, sampling)` | `RealField` (`nx`, `ny`, `values`, `samplingX`, `samplingY`, `sum`, `max`), `ScanMeasurement.image(samplingX:samplingY:)` | **partial**: a two-dimensional array with its sampling; no ensemble axes, metadata or units | useful |
| `DiffractionPatterns(array, sampling, fftshift)` | `RealField` from `Waves.diffractionPattern`, `DiffractionIntensity` (unshifted, with `angularSampling`) | **partial**: the pattern with its sampling in 1/Å; no angular sampling or units stored on the `RealField` | useful |
| `PolarMeasurements` (`integrate`, `integrate_radial`, `differentials`, `to_diffraction_patterns`) | `ScanMeasurement.integrate(detectorRegions:)`, `.integrate(detector:)`, `.integrateRadial(inner:outer:detector:)`, `.differentials(direction1:direction2:)` on a `SegmentedDetector` scan | **partial**: regions, radial limits (truncated to bins as abTEM) and the DPC differentials (second regions minus first, abTEM's order) against abTEM on a planted scan, float64 sums at rtol 1e-7, differentials at 1e-6 (abTEM complex64); the differentials come as two scans, not one complex image; `azimuthal_limits` not offered (abTEM divides them by the radial sampling), `to_diffraction_patterns` not offered; refused where abTEM is silent: no region (abTEM: zeros), a region or radial index below 0 (Python reads it from the end) | useful |
| `RealSpaceLineProfiles`, `ReciprocalSpaceLineProfiles`, `_BaseMeasurement1D.width`, `.interpolate` | `RealSpaceLineProfiles`, `ReciprocalSpaceLineProfiles`, `LineProfiles.width(height:)`, `.interpolate(sampling:gpts:order:endpoint:)`, `ScanMeasurement.lineProfiles(for:)` | **present**: width to 4.5e-8 and interpolate to 5.5e-8 of the maximum against abTEM (abTEM stores both as float32; `assert_allclose` rtol 1e-7 holds at 0.6 of its bound), on the scan's profile and on planted profiles with ensemble axes, orders 0 to 5, both endpoints; `lineProfiles` only for detectors of one number or a vector (abTEM returns other measurement types for segmented and pixelated: a segmented line scan reaches profiles through `integrate`, `integrateRadial` or `differentials`, a pixelated one through `azimuthalAverage`, #9); `RealSpaceLineProfiles.tile`, `ReciprocalSpaceLineProfiles.angular_extent`, `show` and the lazy path not offered | useful |
| `MeasurementsEnsemble`, `BaseMeasurements.to_measurement_ensemble`, `normalize_ensemble` | | **missing**: not planned: Swift arrays; a caller keeps the configurations apart | not planned |
| `IndexedDiffractionPatterns`, `DiffractionPatterns.index_diffraction_spots` | `BeamIntensities(exitWaves:of:exitPlanes:naming:)` (`beams`, `thicknesses`, `intensities`, `intensities(of:)`), `BeamIntensities.frequencyIndex(of:in:)`, `.hkl(atFrequencyIndex:in:)` | **partial** (0.6.0): the zero-order Laue zone beams of a `Slab`'s exit waves named by the crystal's hkl through the slab's integer supercell matrix (exact integers), at every stored thickness, the one pixel a reflection falls in (abTEM's default, no `radius`). Only reflections of the lattice are beams: the cell's centring translations are found from its atoms (`latticeTranslations(of:)`, `isReflection(_:in:)`; any centring, not only the letters), and an hkl they forbid is left out, as abTEM's `centering` leaves it out (SimulatoKit#145: Si [001] listed the fcc-forbidden 1 2̄1 0, where the first-order Laue zone's 1 2̄1 1 lands in projection). Pinned (`tools/pins/beam-intensities/pins.py`) against `index_diffraction_spots` with the strained cell of the box and the lattice's `centering` (F for Si) on Si [110], Si [111], Mg [0001] and Si [001], 200 kV, five thicknesses from 2 to 100 nm: hkl sets and pixels exact, intensities within 1e−10 of the incident beam with `.abTEMFloat32` (the exit-wave pin); the forbidden 002 of Si [110] grows from zero. `naming: .smallestExcitationError()` (#147) gives abTEM's default table: every spot of the pattern under the reflection of smallest excitation error, the higher-order Laue zones included (`Beam.laueZone` is h u + k v + l w), `limit:` for `sg_max`. Pinned (`tools/pins/beam-naming/pins.py`) against `index_diffraction_spots` at its defaults but for `centering` on Si [001] at 0.07 Å, Si [111] and Mg [0001] (200 kV), Si [110], Fe [001] and WS2 [100] (80 kV), two thicknesses each: hkl sets and zones exact, intensities within 1e−10. Named departure: abTEM takes the range of h, k and l from the extent of the cell along x, y and z, which is too short where a is longer than the cell is along x (or b along y, c along z), as in a hexagonal cell or one of unequal edges turned to another zone, and beams inside `g_max` are missing from its table (Mg 8 of 475, WS2 [100] 1062 of 2025); the kit lists them, and the pins complete the grid and leave the rest to abTEM. Method: multislice (Cowley and Moodie, Acta Cryst. 10 (1957) 609) as abTEM's (Madsen and Susi, Open Res. Europe 1 (2021) 24). Not offered: `radius` (a disc), orientation matrices | useful |
| `BaseMeasurements.intensity()` | `Waves.intensity()`, `ComplexField.squaredMagnitude()` | **present** | useful |
| `BaseMeasurements.real()`, `.imag()` | `ComplexField.real`, `.imaginary` | **partial**: raw arrays, not measurements | useful |
| `BaseMeasurements.phase()`, `.abs()` | | **missing**: planned: SimulatoCore | useful |
| `BaseMeasurements.reduce_ensemble()` | the mean in `STEM.scan` | **partial**: the mean over configurations only | useful |
| `BaseMeasurements.relative_difference(other, min_relative_tol)` | `RealField.relativeDifference(to:minimumRelativeTolerance:)` | **partial** (#107): on images; 100 (a − b) / a in abTEM's order where \|a\| ≥ tol × max(a), NaN elsewhere (a NaN in the image makes all NaN, as NumPy's max); pinned at rtol 1e−7 (float64) on a planted 7 × 9 image with tolerance 0 and 0.2 (`tools/pins/image-crop-difference/pins.py`, held inline); named departure: images of different samplings are refused (abTEM compares any two of one shape); other measurement types not offered | useful |
| `poisson_noise(dose_per_area, total_dose, samples, seed)` (`BaseMeasurements`, `DiffractionPatterns`, `PolarMeasurements`) | `ScanMeasurement.poissonNoise(dose:seed:)`, `.poissonNoise(dosePerArea:samplingX:samplingY:seed:)` | **partial**: values × dose, clipped at 0, one Poisson draw each; `samples:` returns that many independent draws as an array (abTEM's sample axis; at most `memoryLimit` bytes), statistically tested; mean and variance pinned statistically from 0.5 to 800 electrons; the kit's own generator, not NumPy's stream (a seed repeats on the kit, not against abTEM); a dose sequence (abTEM's dose axis) and noise on an `Images` / `Waves` object not offered (0.3.0); a NaN or infinite value, or a mean above 1e18, is refused (NumPy raises on NaN; the kit's draw would not end) | study |
| `DiffractionPatterns.integrate_radial(inner, outer, offset)` | `AnnularDetector.detect(_:)` | **partial**: only as a detector on an exit wave's `DiffractionIntensity`; not a method of a stored pattern; `offset` not offered | useful |
| `DiffractionPatterns.polar_binning(nbins_radial, nbins_azimuthal, inner, outer, rotation, offset)` | `SegmentedDetector.detect(_:)` | **partial**: as the row above | useful |
| `DiffractionPatterns.radial_binning(step_size, inner, outer)` | | **missing**: planned: SimulatoDetector | useful |
| `DiffractionPatterns.azimuthal_average(max_angle, radial_sampling, weighting_function, width)` | `RealField.azimuthalAverage(beam:maxAngle:radialSampling:weighting:width:)` on one centred pattern, `ScanMeasurement.azimuthalAverage(grid:beam:maxAngle:radialSampling:weighting:width:)` on a `PixelatedDetector` scan (line or grid) | **present**: rings at 0, Δ, 2Δ, … below the maximum angle, `.step` or `.gaussian` weighting, as `ReciprocalSpaceLineProfiles`; pinned against abTEM 1.0.10 on planted 9 × 8 and 8 × 6 patterns (both weightings, custom sampling, width and maximum angle, an empty ring) at rtol 1e−7, the `assert_allclose` defaults (abTEM states none; `tools/pins/azimuthal/pins.py`); the sums are float64 where abTEM sums a float32 pattern in float32 (about 1e−7 relative on float32 data). Over a scan the scan axes are the profiles' ensemble axes (abTEM's ensemble axes), every position bit for bit the single-pattern average (#9). Refused where abTEM is silent or returns NaN: a radial sampling, width or maximum angle that is not finite and positive, a million rings or more. Method: Madsen and Susi, Open Res. Europe 1 (2021) 24 | useful |
| `DiffractionPatterns.center_of_mass(units)` | `CenterOfMassDetector(maxAngle:units:)` | **partial**: Σ P·α over the pixelated detector's crop in mrad or 1/Å, not divided by Σ P (as abTEM), pinned within 1e−5 of abTEM's complex64 result (0.3.0); a detector on the exit wave, not a method of a stored pattern; `integrated_center_of_mass` is `ScanMeasurement.integratedCenterOfMass` (next row) | study |
| `DiffractionPatterns.integrated_center_of_mass()` | `ScanMeasurement.integratedCenterOfMass(samplingX:samplingY:)` of a `CenterOfMassDetector` scan | **present**: abTEM's centre of mass through the kit 2e−16 (rtol 1e−7 default); the kit's own centre of mass 5e−8 (its COM is registered at 1e−5); no scaling beyond abTEM's (units of the COM times Å, minimum 0) | study |
| `Images.integrate_gradient` | `RealField.integratingGradient(x:y:)`, `ComplexField.integratedGradient(samplingX:samplingY:)` | **present** within assert_allclose float64 defaults (rtol 1e−7, atol 1e−12 of the max); measured 8e−16 of the maximum on even, odd, mixed, 2×3 and random (Nyquist) fields; planted potentials recovered to 1e−9 of their range | study |
| `integrate_disc` (`Images.integrate_disc`) | `RealField.integrateDisc(x:y:radius:mean:border:interpolate:memoryLimit:)` | **present** same tolerance; measured 2e−15 relative; `interpolate` resamples the image to that sampling first (`Images.interpolate`, method "fft"), pinned at rtol 1e−7 on three discs including one that wraps (`tools/pins/image-interpolate/pins.py`, held inline); the resampled image's complex working array, 16 bytes a point, takes at most `memoryLimit` bytes | study |
| `Images.tile` | `RealField.tiled(repetitionsX:repetitionsY:)` | **present** exact | useful |
| `DiffractionPatterns.crop(max_angle, max_frequency, gpts)` | `Waves.diffractionPattern(maxAngle: .cutoff / .full)`, `PixelatedDetector(maxAngle:)` | **partial**: the crop is chosen when the pattern is made; not a method of a stored pattern | useful |
| `Images.interpolate(sampling, gpts, method, boundary, order, normalization, cval)` | `RealField.interpolated(rows:columns:normalization:memoryLimit:)`, `.interpolated(samplingX:samplingY:normalization:memoryLimit:)` | **partial**: method "fft" (crop or zero-pad in Fourier space, periodic), `normalization` "values" (scaled by new / old points) or "intensity"; a sampling gives ⌈extent / sampling⌉ points; pinned at rtol 1e−7 against abTEM in float64 on up, down and mixed resamplings of a planted 5 × 6 image (`tools/pins/image-interpolate/pins.py`, held inline); method "spline" (with `boundary`, `order`, `cval`) not offered; an axis of one point is refused (abTEM keeps its zero frequency) | useful |
| `DiffractionPatterns.interpolate(sampling, gpts)` | | **missing**: planned: SimulatoCore | useful |
| `DiffractionPatterns.gaussian_source_size(sigma)` | `ScanMeasurement.gaussianSourceSize(sigma:samplingX:samplingY:)` | **present**: scipy `gaussian_filter` over the two scan axes, mode wrap, radius ⌊4σ + ½⌋; pinned at rtol 1e−7 (float64) incl. a σ that wraps the scan (0.3.0); a kernel radius above 2^23 scan pixels is refused | study |
| `DiffractionPatterns.bandlimit`, `.block_direct`, `.tile_scan` | | **missing**: planned: SimulatoDetector | useful |
| `Images.crop(extent, offset, centered)` | `RealField.cropped(extentX:extentY:offsetX:offsetY:)`, `.croppedCentered(extentX:extentY:)`, `RealField.extent` | **present** (#107): the window's corner and size are round(n × length / image extent), half to even as NumPy, and a window past the far edge is cut there as NumPy's slice; exact against abTEM on five windows of a planted 7 × 9 image (`tools/pins/image-crop-difference/pins.py`); an extent larger than the image refused (as abTEM), and also a negative offset, a non-finite length and a window of no pixel (abTEM returns an empty image) | useful |
| `_BaseMeasurement2D.gaussian_filter(sigma, boundary, cval)` | `RealField.gaussianFiltered(sigmaX:sigmaY:boundary:)` (`FilterBoundary`: `.periodic`, `.reflect`, `.constant(_:)`) | **present** (#105): σ in Å per axis over the sampling, then scipy `gaussian_filter` as abTEM calls it (truncate 4, radius ⌊4σ + ½⌋, axis 0 then 1, scipy's symmetric-kernel sum); pinned at rtol 1e−7 (float64) on a planted 7 × 9 image for each boundary, σ per axis, on one axis, and a kernel wider than the image; a negative or non-finite σ, a kernel radius above 2^23 pixels and a non-finite constant refused; lazy (dask) images do not apply | useful |
| `interpolate_line`, `interpolate_line_at_position` | `RealField.interpolateLine`, `.interpolateLineAtPosition` (images), `.interpolateReciprocalLine`, `.interpolateReciprocalLineAtPosition` (centred patterns) | **present**: 38 lines on a 24 × 18 image and a 21 × 20 pattern against abTEM, orders 0 to 5, width, margin, fractional, both endpoints: 3.5e-14 of the maximum, `assert_allclose` ratio below 1.2e-5 of its bound; `end` is required (abTEM's `(0, extent[0])` default not offered); a pattern is assumed centred (zero frequency at n / 2); complex and lazy arrays not offered; in SimulatoDetector, not SimulatoCore, because `LineScan` lives in SimulatoProbe | study |
| `Images.scan_noise(dwell_time, flyback_time, rms_power, ...)`, `Images.diffractograms()` | | **missing**: not planned for now: scan-noise modelling; diffractograms are the field of an image-analysis kit | not planned |
| `BaseMeasurements.show`, `to_zarr`, `to_tiff`, `to_hyperspy`, `to_data_array`, `to_quantem` | | **missing**: not planned: plotting and file formats | not planned |

## Other abTEM capabilities

| abTEM | SimulatoKit | State | Priority |
|---|---|---|---|
| `SMatrix`, `SMatrixArray` (PRISM) | | **missing**: not planned in 2026 (a later acceleration step) | not planned |
| `BlochWaves`, `StructureFactor` | | **missing**: not planned for now (DiffractoKit owns structure factors; Bloch waves a possible later slice) | not planned |
| `inelastic.core_loss`, `inelastic.plasmons`, `transition_potential_*` | | **missing**: not planned: SpectroKit's domain if ever | not planned |
| `mtf.py` (detector MTF), `noise.py` | | **missing**: planned: SimulatoDetector (with the noise rows above) | useful |
| `reconstruct.py` (ptychography), `mcf.py`, `magnetism`, `finite_difference.py` | | **missing**: not planned: research modules outside the kit's scope | not planned |
| `array.stack`, `concatenate`, `from_zarr`, dask laziness | | **missing**: not planned: Swift arrays; laziness is FormatoKit's | not planned |
| `visualize`, `show_atoms` | | **missing**: not planned: the kits have no UI | not planned |

## Backends

abTEM runs on NumPy, or on CuPy with `device="gpu"`. SimulatoKit has two backends behind one API (`Backend`, passed to
`Multislice.run`, `Multislice.runBatch` and `STEM.scan`; a `Potential` on `.metal` builds on the GPU):

| | Precision and engine | Role | Agreement |
|---|---|---|---|
| `.cpu` | float64, Accelerate; a batch of positions on at most 8 threads, equal to sequential runs (exact today) | the reference | against abTEM 1.0.10 (float64 configuration) at the pins' bounds: the potential and multislice pins (V 1e−11 × max V, exit waves, intensities and patterns 1e−10 × max with `.abTEMFloat32`; 1e−6 with `.exact`), the detector pins (annular and pixelated 1e−10, segmented 1e−6) and the CTF pins (kernels 1e−12, images 1e−10) |
| `.metal` | float32, MPSGraph FFT | abTEM's `device="gpu"` counterpart | against `.cpu`, `MetalAccuracy.registered`: exit wave 1e−4, intensity and pattern 2e−4 of the maximum; Σ\|ψ\|² 1.5e−6 per slice; scans 2e−4; V built on the GPU 1e−5 × max V, GPU probe 1e−5 × max \|ψ\|, grids to 1024²; a 90 × 75 grid with and without tilt (0.3.0) |

The Metal bounds hold to 100 slices; MPSGraph's float32 FFT is not exactly unitary, a known
limit (`tools/metal-fft-gain`; README "Known limits"). The CTF (`Waves.applying`) runs on the CPU only. A Metal result beyond a bound is a
failure of the Metal path, never a tolerance to widen. `MetalAccuracy.registered` carries these bounds as a value.

Execution choices are parameters (`ExecutionOptions`, passed as `options:`; 0.2.0):
threads, Metal batch memory and shapes, the CPU scan chunk, the renormalisation, the executable cache, the progress interval
(0.6.0), the Metal transmission cache (#122). abTEM's nearest counterparts are its `max_batch`, `pbar` and dask settings, which are not counted as missing options
above.

## Not abTEM's, SimulatoKit's own

- The Metal backend (`Backend.metal`) and the batched scan (`Multislice.runBatch`), registered against the CPU path; MPSGraph's float32 FFT gain is a known limit
  (`tools/metal-fft-gain`).
- The simulation plan (`SimulationPlan`, #91): before a run, the sampling from the largest angle the result needs
  (min(0.05 Å, λ / (3 β)), abTEM's two-thirds antialias band), abTEM's gpts for it rounded up to lengths with factors 2,
  3 and 5 axis by axis (both samplings at most the rule's), the cutoff angles (about β), slices, steps and FFTs, the GPU
  memory a cold run peaks at (per wave in a batch 40 N; from the atoms 52 N per element, from built slices 4 N per slice
  and 16 N; 8 N per distinct propagator and 4 N for the aperture; a probe run's 8 N spectrum and 4 N intensities per
  wave; 8 N per further stored plane), fitted within 25 % to peaks measured on the reference Mac for HRTEM, CBED and STEM
  at 256² to 1024² (#92; a warm run peaks at about 0.6 to 0.7 of it), and a time from a measured rate; a plan over 4096²,
  the device's largest buffer or the budget (half of Metal's recommended working set, at most a quarter of the memory) is
  refused with a coarser sampling that fits.
- The CPU batch on up to `ExecutionOptions.maximumCPUThreads` (8 by default) threads, equal to sequential runs (exact today).
- A scan does its position-independent work once (#61): each potential is prepared once for all its chunks of positions,
  the probe's aperture and aberration phase once for all positions, and with frozen phonons the probe's spectrum, the CPU
  FFT plans and the propagators once for every configuration (`STEM.scan`, `STEMRun`, `STEM.scanFrozenPhonons`). The
  numbers do not change (bit for bit on `.cpu`, tested by counting the work and comparing the values).
- Slices that repeat are built once (#122). Two slices with the same atoms (atomic number, x and y, in order; the
  infinite projection reads nothing else) share one potential and one transmission function, bit for bit on `.cpu`; a
  `ProjectedPotential` carries that grouping from `Potential.build()` (slices made elsewhere are all taken as distinct,
  nothing is compared). On `.metal` each distinct slice's transmission is made once at preparation and kept (8 N each, up to
  `ExecutionOptions.metalTransmissionCacheBytes`, 1 GiB by default), within `MetalAccuracy.registered` of a run that
  builds it in every step; a run with more distinct slices than fit builds them in every step, and `SimulationPlan` says
  which (`cachesTransmissions`, `Memory.transmissionCache`). A crystal slab repeats its slices every period; a
  frozen-phonon configuration repeats none.
- Progress and cancellation (0.6.0): `Multislice.run`, `Multislice.runBatch` and `STEM.scan` take a `SimulationProgress`
  handler (at most ten calls a second by default, none after a cancel, no fraction while a run prepares) and stop with
  `CancellationError` after the slice (`.cpu`) or chunk of about 50 to 150 ms (`.metal`) under way; a Metal run takes the
  engine lock per chunk, so two runs interleave. `STEMRun` keeps a stopped scan's finished positions and configurations and
  continues it: equal to an uninterrupted run bit for bit on `.cpu` (tested), within `MetalAccuracy.registered` on `.metal`.
  `STEMRun.advance(pausingWhen:progress:)` (#134) returns between two rounds (`.cpu`) or batches (`.metal`) when asked and
  keeps the configuration's transmissions, so a run paused any number of times builds each potential and each probe once
  (tested by counting the work) and equals the run that was not paused; a Metal pause falls on a batch boundary, so its batches are
  the same too. A cancel frees the transmissions; `releasePreparation()` frees those of a paused run.
  A handler changes no `.cpu` number (tested bit for bit) and no `.metal` kernel.
- The constants of the CTF closed forms as parameters (`factor:` of `scherzerDefocus`, 1.5 by default as abTEM; `divisor:` of
  `pointResolution`, 6; `oversampling:` of `nyquistSampling`, 4).
- `LobatoParameterization.PiConstant` (shared by `KirklandParameterization`): the exact π by default, abTEM's float32 π on request.
- `Parameterization`: `.standard` (Lobato, exact π) by default, `.kirkland` on request (abTEM's `parametrization=`).
- The slab builder's choices around `orthogonalize_cell` (0.6.0): the turn to the zone axis (z along [u v w], pointing at
  the source; x along the shortest lattice row at right angles, the one closest to py4DSTEM's in-plane reference on a tie,
  py4DSTEM's reference when no row is at right angles; the orientation in DiffractoKit's and py4DSTEM's convention, checked
  against py4DSTEM's matrices); the repetition ladder 5, 10, 20, 40 under a strain limit (0.1 % by default, a typed refusal
  with the least strain found); coordinates within 1e−6 Å of a face set on it; slices that repeat with the period
  (⌈period / s⌉ per period) and a shift along z of j h / 720 that keeps every atomic plane farthest from a slice boundary
  (0.48 Å on Si [110] with slices of 0.96 Å). The slab's z is depth below the entrance face, the face nearest the source: each unit is mirrored z → period − z
  after the shift, since the multislice transmits from z = 0 along +z as abTEM does (#126). Mirroring crystal and beam
  together leaves the exit wave's (x, y) unchanged, so images and patterns stay as seen from the source, DiffractoKit's view (the potential holds the mirror image of the
  crystal on purpose: it is the real crystal in a frame where the beam travels +z);
  the slab and beam-intensity pins feed abTEM the same mirrored atoms.
- Beam intensities by hkl (0.6.0): by default (`naming: .zeroOrderZone`) only beams of the zero-order Laue zone ((V hkl)_z = 0), within the cutoff pattern and |g| at most its largest frequency (abTEM's default `g_max`). abTEM labels each pixel with the indexed reflection of smallest excitation error, which near the first-order Laue ring can be a higher-order reflection that projects onto the same pixel; the kit names the pixel by its zero-order hkl (the value is the same pixel). abTEM's default `sg_max` (`estimate_necessary_excitation_error`) leaves zero-order beams beyond about √(2 g_max) unindexed; the pin passes λ g_max² / 2 so every one is. The pinned zero-order cases have no pixel where the two labels differ. `naming: .smallestExcitationError()` names as abTEM does (#147); a pixel in both tables has one intensity.
- The sign of a higher-order Laue zone (#147): the slab's zone axis points at the source and its z is depth, so the Ewald sphere cuts the zones h u + k v + l w > 0. abTEM gives the same names when its `cell` is that of the mirrored atoms, inv(V) diag(box) diag(1, 1, −1); with the unmirrored cell it calls the ring's (h k l) by (h k −l). Si [111] tells the two apart without abTEM's rule, since its orders +1 and −1 fall on different pixels: the ring is bright on those of order +1 (tested, and checked by the generator).
## Known limits and decisions

Open work is in the [issues](https://github.com/EMSuite/SimulatoKit/issues), including the ones closed as *not planned*
and parked for later (quiet-run benchmarks #5, real cells #6, FFT path #43). Speed against abTEM and NumPy is in
`docs/benchmarks.md`.

- **FFT with a prime factor above 7:** lengths off vDSP that factor into 2, 3, 5 and 7 run a mixed-radix FFT; 506²
  (2 × 11 × 23) stays on Bluestein, 1.6x slower than NumPy. The numbers are right (rtol 1e−7).
- **Rows measured on a loaded machine:** `fft2+ifft2` at 192² to 512², multislice and frozen phonons at 192², the probe build
  at 192² to 512² against abTEM float32; re-measure in a quiet run before changing anything.
- **Metal:** the bounds hold to 100 slices and grids to 1024²; past 300 slices with the renormalisation is not measured.
  `MetalAccuracy.covers(nx:ny:slices:)` says whether a run lies inside that range (0.6.0). The kit neither refuses a run
  beyond it nor falls back to `.cpu` (a 2048² run on the CPU takes hours): the caller decides, and the app marks such a result.
- **Not ported:** `CrystalPotential` (a unit potential repeated, frozen phonons per cell; its API is undecided); non-orthogonal
  boxes in `AtomicStructure` and `periodic=False` (a crystal is turned and cut by `SlabBuilder` first; the kit keeps its own
  structure types, `docs/adr/0001-standalone-structure-types.md`); finite projection; the Peng and Ewald parametrisations;
  Debye–Waller tables; `PolarMeasurements.to_diffraction_patterns` and `azimuthal_limits`.
- **Lobato π:** the pins use `LobatoParameterization(piConstant: .abTEMFloat32)`; with the default `.exact` results differ by
  about 2.6e−8 of the maximum.
- **Kirkland π:** abTEM 1.0.10 takes π² inside Kirkland's f as the float32 square of the float32 π (9.86960506439209, not
  the float32 π² of the Lobato function) and the exact π elsewhere; `.abTEMFloat32` reproduces it, the default `.exact`
  moves f by up to about 2e−8 of its maximum (π² itself by 6.7e−8 relative).
- **abTEM's cut drops atoms:** `orthogonalize_cell` cuts with ASE's `cut`, which wraps fractional coordinates with `% 1.0`;
  a coordinate a rounding error below zero lands on the far face of the new cell and is dropped (Al and Cu [111] keep 23
  of 24 atoms in abTEM 1.0.10). The kit takes the new cell's atoms by exact lattice arithmetic (det V × the cell's atoms,
  checked); the pins call `orthogonalize_cell` with `origin` moved off the atoms where the plain call falls short.
- **Partly occupied sites:** refused by the slab builder (`SimulatoError.partialOccupancy`); abTEM has no equivalent.
- **`WavesDetector` pins:** abTEM 1.0.10's own `probe.scan(..., WavesDetector(gpts=...))` raises a broadcast error; the pins
  use `probe.multislice` then `WavesDetector(gpts).detect`, abTEM's per-wave code.
