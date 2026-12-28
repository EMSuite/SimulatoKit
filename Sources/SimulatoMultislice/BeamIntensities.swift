//
//  BeamIntensities.swift
//  Role: the dynamical intensity of each zone-axis beam of a slab's exit waves, named by the crystal's Miller indices, at
//        every stored thickness (abTEM 1.0.10 `DiffractionPatterns.index_diffraction_spots` with no radius: the value of
//        the one pixel a reflection falls in, not a disc). The pixel of a reflection comes from the slab's integer
//        supercell matrix V, so the indices are exact: the crystal's hkl sits at the box frequency V hkl, and a beam of
//        the zero-order Laue zone has (V hkl)_z = 0. Only reflections of the lattice are beams: an hkl that a centring
//        translation of the cell forbids (Si's F: mixed parity) is left out, as abTEM's `centering` leaves it out, because
//        its pixel holds a higher-order Laue zone reflection seen in projection (SimulatoKit#145). With
//        `Naming.smallestExcitationError` those pixels are beams too, each named as abTEM's defaults name it: by the
//        reflection nearest the Ewald sphere of all that project onto it (SimulatoKit#147).
//

import SimulatoCore

/// The intensity of each beam in a slab's exit waves, named by the crystal's hkl, at every stored thickness: the kit side of
/// a dynamical spot table with a thickness slider. The beams are those of the zero-order Laue zone, or every spot of the
/// pattern with the higher-order zones under their own names (``Naming``).
public struct BeamIntensities: Sendable, Hashable {
    /// Which reflection names a pixel of the pattern. Reflections of different Laue zones project onto the same pixel; the
    /// intensity there is the same whichever names it.
    public enum Naming: Sendable, Hashable {
        /// By the reflection of the zero-order Laue zone, h u + k v + l w = 0; a pixel that holds none is not listed.
        case zeroOrderZone
        /// By the reflection of smallest excitation error |s| of every Laue zone, the one nearest the Ewald sphere, as abTEM
        /// 1.0.10's `index_diffraction_spots`: the rings of the higher-order Laue zones carry their own hkl. A pixel whose
        /// smallest |s| is over `limit` [1/Å] is not listed; nil is abTEM's default `sg_max`, λ g_max, with g_max the
        /// pattern's largest frequency (`.infinity` sets no limit; |g| stays at most g_max, as in abTEM). The error is that
        /// of a beam along the zone axis: a wave's `tilt` does not enter it, as it does not enter abTEM's unless orientation
        /// matrices are passed.
        ///
        /// Past |g| = √(1 / (λ c)), c the repeat along the beam, a higher-order reflection can lie nearer the sphere than the
        /// zero-order one on its pixel, and the pixel takes its name. Ask for ``zeroOrderZone`` to read it by the other.
        case smallestExcitationError(limit: Double? = nil)
    }

    /// One beam: a pixel of the pattern under the name of one reflection.
    public struct Beam: Sendable, Hashable {
        /// The crystal's Miller indices, in the cell the slab was built from (h a* + k b* + l c*).
        public let hkl: SIMD3<Int>
        /// The beam's signed frequency index on the exit waves' grid: it sits at (index.x / extent x, index.y / extent y)
        /// in 1/Å, the zero frequency at (0, 0).
        public let index: SIMD2<Int>
        /// The spatial frequency [1/Å] in the slab's box frame.
        public let spatialFrequency: SIMD2<Double>
        /// The order of the Laue zone the reflection lies in, h u + k v + l w for the zone axis [u v w] in lowest terms, which
        /// points at the source: 0 for the zero-order zone, positive for the zones the Ewald sphere cuts.
        public let laueZone: Int
    }

    /// The beams, by |g| and then by hkl (h first).
    public let beams: [Beam]
    /// The thickness of each exit wave [Å]: 0 for the incident wave, else the sum of the slices up to and including its
    /// plane.
    public let thicknesses: [Double]
    /// `intensities[t][b]`: beam b at thickness t, the diffraction pattern's value at the beam's pixel (abTEM's
    /// `diffraction_patterns()`; for a plane wave a fraction of the incident beam).
    public let intensities: [[Double]]

    /// The beams that the exit waves' cutoff pattern holds (abTEM's `diffraction_patterns(max_angle="cutoff")`, |g| at most
    /// its largest frequency, abTEM's default `g_max`), named by `naming` (the zero-order Laue zone's unless given), read
    /// in each wave of `exitWaves`. Only reflections of the crystal's lattice are beams (``isReflection(_:in:)``): a centred
    /// cell's forbidden hkl is left out, as abTEM 1.0.10's `index_diffraction_spots` with the lattice's `centering`.
    ///
    /// `exitWaves` are the waves of a run through the slab's slices (`Potential(structure: slab.structure, ...,
    /// sliceThicknesses: slab.sliceThicknesses)`) with `exitPlanes`, in plane order, as `Multislice.run` returns them.
    /// - Throws: `SimulatoError.invalidShape` when the wave count is not the plane count or the waves are on different
    ///   grids; `gridMismatch` when the grid's extent is not the slab's box; `invalidExitPlanes` as ``ExitPlanes``;
    ///   `mixedEnergies` for waves of different energies named by excitation error.
    public init(exitWaves: [Waves], of slab: Slab, exitPlanes: ExitPlanes = .last,
                naming: Naming = .zeroOrderZone) throws {
        let planes = try exitPlanes.planes(sliceCount: slab.sliceThicknesses.count)
        guard exitWaves.count == planes.count, let first = exitWaves.first else {
            throw SimulatoError.invalidShape("\(planes.count) exit planes need \(planes.count) waves, got \(exitWaves.count)")
        }
        let grid = first.grid
        for w in exitWaves where !w.grid.matches(grid) {
            throw SimulatoError.invalidShape("the exit waves are on different grids")
        }
        // The excitation error is that of one wavelength.
        if naming != .zeroOrderZone, let other = exitWaves.first(where: { $0.beam.energy != first.beam.energy }) {
            throw SimulatoError.mixedEnergies(first: first.beam.energy, other: other.beam.energy)
        }
        let box = slab.structure.box
        guard abs(grid.extentX - box.x) <= 1e-9 * box.x, abs(grid.extentY - box.y) <= 1e-9 * box.y else {
            throw SimulatoError.gridMismatch
        }
        var thicknesses: [Double] = []
        thicknesses.reserveCapacity(planes.count)
        var sum = 0.0, done = 0
        for p in planes {
            while done <= p {
                sum += slab.sliceThicknesses[done]
                done += 1
            }
            thicknesses.append(p < 0 ? 0 : sum)
        }
        let beams = Self.beams(of: slab, on: grid, wavelength: first.beam.wavelength, naming: naming)
        let fft = try FFT2D(nx: grid.nx, ny: grid.ny)
        var intensities: [[Double]] = []
        intensities.reserveCapacity(exitWaves.count)
        for w in exitWaves {
            var f = w.field
            if w.normalization == .values {
                let n = Double(grid.count)
                for i in f.real.indices {
                    f.real[i] /= n
                    f.imaginary[i] /= n
                }
            }
            fft.forward(&f)
            var row: [Double] = []
            row.reserveCapacity(beams.count)
            for beam in beams {
                let ix = Self.wrap(beam.index.x, grid.nx), iy = Self.wrap(beam.index.y, grid.ny)
                let re = f.real[ix * grid.ny + iy], im = f.imaginary[ix * grid.ny + iy]
                row.append(re * re + im * im)
            }
            intensities.append(row)
        }
        self.beams = beams
        self.thicknesses = thicknesses
        self.intensities = intensities
    }

    /// The position of `hkl` in ``beams``, nil when it is not among them.
    public func beamIndex(of hkl: SIMD3<Int>) -> Int? {
        beams.firstIndex { $0.hkl == hkl }
    }

    /// The intensity of `hkl` at every stored thickness, nil when it is not among the beams.
    public func intensities(of hkl: SIMD3<Int>) -> [Double]? {
        guard let b = beamIndex(of: hkl) else { return nil }
        return intensities.map { $0[b] }
    }

    // MARK: The reflections of the lattice

    /// Whether `hkl` is a reflection of the slab's crystal lattice: h·t is a whole number for every translation t of the
    /// cell that maps its atoms onto themselves (``latticeTranslations(of:)``). A primitive cell has none, so every hkl is one;
    /// an F-centred cell (Si, Al, Au) forbids mixed parity, an I-centred one (Fe) an odd h + k + l, whatever the letters, as
    /// abTEM's `get_reflection_condition` for the lattice's `centering`. A glide or screw does not count: Si 002 is a
    /// reflection, zero kinematically, dynamically not.
    /// Reads every atom of the unit; for many hkl, take ``latticeTranslations(of:)`` once and
    /// ``isReflection(_:translations:)``.
    public static func isReflection(_ hkl: SIMD3<Int>, in slab: Slab) -> Bool {
        isReflection(hkl, translations: latticeTranslations(of: slab.unit))
    }

    /// The translations of the crystal's cell, in the cell's fractional coordinates within [0, 1), that map every atom of the
    /// unit onto an atom of the same element and occupancy, other than the lattice vectors: the centring of the cell (F:
    /// (0, ½, ½), (½, 0, ½), (½, ½, 0)). Empty for a primitive cell or a model with no repeat.
    ///
    /// The unit's atoms, in the box's fractional coordinates f, sit in the cell at f V (r = f B and B = V C, B the box and C
    /// the cell, both as rows), taken modulo 1; the candidates move one atom of the rarest element onto another of it.
    public static func latticeTranslations(of unit: OrthogonalUnit) -> [SIMD3<Double>] {
        let box = unit.structure.box
        let v = unit.supercell
        let steps = 10_000   // positions to 1e-4 of a cell edge: far below an atomic spacing, far above rounding
        func cellFraction(_ p: SIMD3<Double>) -> SIMD3<Double> {
            let f = SIMD3(p.x / box.x, p.y / box.y, p.z / box.z)
            var c = SIMD3<Double>(0, 0, 0)
            for k in 0..<3 {
                c[k] = f.x * Double(v[0][k]) + f.y * Double(v[1][k]) + f.z * Double(v[2][k])
            }
            return c
        }
        func wrap(_ n: Int) -> Int {
            let w = n % steps
            return w < 0 ? w + steps : w
        }
        func step(_ x: Double) -> Int { wrap(Int((x * Double(steps)).rounded())) }
        struct Site: Hashable {
            let atomicNumber: Int
            let occupancy: Int
            let cell: SIMD3<Int>
        }
        func site(_ z: Int, _ occupancy: Double, _ c: SIMD3<Double>) -> Site {
            Site(atomicNumber: z, occupancy: Int((occupancy * 1e6).rounded()), cell: SIMD3(step(c.x), step(c.y), step(c.z)))
        }
        var sites = Set<Site>()
        var positions: [(z: Int, occupancy: Double, cell: SIMD3<Double>)] = []
        for atom in unit.structure.atoms {
            let c = cellFraction(atom.position)
            let wrapped = c - c.rounded(.down)
            if sites.insert(site(atom.atomicNumber, atom.occupancy, wrapped)).inserted {
                positions.append((z: atom.atomicNumber, occupancy: atom.occupancy, cell: wrapped))
            }
        }
        guard positions.count > 1 else { return [] }
        var counts: [Int: Int] = [:]
        for p in positions { counts[p.z, default: 0] += 1 }
        let rarest = counts.min { $0.value != $1.value ? $0.value < $1.value : $0.key < $1.key }!.key
        let anchors = positions.filter { $0.z == rarest }
        let origin = anchors[0].cell
        var found: [SIMD3<Double>] = []
        for other in anchors.dropFirst() {
            var t = other.cell - origin
            t -= t.rounded(.down)
            // A moved atom's stored bin is its rounding; a coordinate near a half step can round either way by an ulp, so the
            // lookup tries both neighbouring bins on each axis (floor and floor + 1 of x · steps).
            func present(_ z: Int, _ occupancy: Double, _ c: SIMD3<Double>) -> Bool {
                let o = Int((occupancy * 1e6).rounded())
                let lo = SIMD3(Int((c.x * Double(steps)).rounded(.down)), Int((c.y * Double(steps)).rounded(.down)),
                               Int((c.z * Double(steps)).rounded(.down)))
                for dx in 0...1 {
                    for dy in 0...1 {
                        for dz in 0...1 {
                            let key = SIMD3(wrap(lo.x + dx), wrap(lo.y + dy), wrap(lo.z + dz))
                            if sites.contains(Site(atomicNumber: z, occupancy: o, cell: key)) { return true }
                        }
                    }
                }
                return false
            }
            guard positions.allSatisfy({ present($0.z, $0.occupancy, $0.cell + t) }) else { continue }
            found.append(t)
        }
        return found
    }

    /// Whether h·t is a whole number (within 1e−3, far below the 1/6 or more a centring's phase moves) for every translation
    /// t of ``latticeTranslations(of:)``: the form to use for many hkl, as ``isReflection(_:in:)`` reads every atom of the
    /// unit on each call.
    public static func isReflection(_ hkl: SIMD3<Int>, translations: [SIMD3<Double>]) -> Bool {
        translations.allSatisfy { t in
            let phase = Double(hkl.x) * t.x + Double(hkl.y) * t.y + Double(hkl.z) * t.z
            return abs(phase - phase.rounded()) <= 1e-3
        }
    }

    // MARK: The integer map

    /// The signed frequency index on the slab's grid of the crystal reflection `hkl`: (r_x (V hkl)_x, r_y (V hkl)_y), r the
    /// slab's lateral repeats; nil when hkl is not in the zero-order Laue zone ((V hkl)_z ≠ 0).
    public static func frequencyIndex(of hkl: SIMD3<Int>, in slab: Slab) -> SIMD2<Int>? {
        let v = slab.unit.supercell
        let m = SIMD3(dot(v[0], hkl), dot(v[1], hkl), dot(v[2], hkl))
        guard m.z == 0 else { return nil }
        return SIMD2(slab.repeats.x * m.x, slab.repeats.y * m.y)
    }

    /// The crystal reflection of the zero-order Laue zone at the signed frequency index `index` of the slab's grid,
    /// hkl = V⁻¹ (index.x / r_x, index.y / r_y, 0) in exact integers; nil when no reflection of the crystal sits there.
    public static func hkl(atFrequencyIndex index: SIMD2<Int>, in slab: Slab) -> SIMD3<Int>? {
        let r = slab.repeats
        guard index.x % r.x == 0, index.y % r.y == 0 else { return nil }
        return hkl(atBoxFrequency: SIMD3(index.x / r.x, index.y / r.y, 0), of: slab.unit)
    }

    /// The crystal reflection at the frequency `u` of the unit's box, hkl = V⁻¹ u in exact integers; nil when none sits there.
    static func hkl(atBoxFrequency u: SIMD3<Int>, of unit: OrthogonalUnit) -> SIMD3<Int>? {
        let v = unit.supercell
        // V⁻¹ = [b × c | c × a | a × b] / det V for the rows a, b, c of V.
        let bc = cross(v[1], v[2]), ca = cross(v[2], v[0]), ab = cross(v[0], v[1])
        let det = dot(v[0], bc)
        guard det != 0 else { return nil }
        let x = bc.x * u.x + ca.x * u.y + ab.x * u.z
        let y = bc.y * u.x + ca.y * u.y + ab.y * u.z
        let z = bc.z * u.x + ca.z * u.y + ab.z * u.z
        guard x % det == 0, y % det == 0, z % det == 0 else { return nil }
        let h = SIMD3(x / det, y / det, z / det)
        guard dot(v[0], h) == u.x, dot(v[1], h) == u.y, dot(v[2], h) == u.z else { return nil }
        return h
    }

    /// The zone axis [u v w] the unit's z runs along, in lowest terms: its third supercell row without the common factor.
    static func zoneAxis(of unit: OrthogonalUnit) -> SIMD3<Int> {
        func divisor(_ a: Int, _ b: Int) -> Int { b == 0 ? abs(a) : divisor(b, a % b) }
        let row = unit.supercell[2]
        let common = max(1, divisor(divisor(row.x, row.y), row.z))
        return SIMD3(row.x / common, row.y / common, row.z / common)
    }

    /// The reflection that names the box frequency (ux, uy) by ``Naming/smallestExcitationError(limit:)``: of the lattice's
    /// reflections hkl with (V hkl)_xy = (ux, uy), |g| ≤ `gMax` and |s| ≤ `limit`, the one of smallest |s|.
    ///
    /// s = −g_z − λ|g|² / 2 with g_z along the beam (abTEM's `excitation_errors`). The unit's z points at the source, so
    /// g_z = −(V hkl)_z / period: the Ewald sphere cuts the zones of positive order.
    static func nearestReflection(_ ux: Int, _ uy: Int, _ frequency: SIMD2<Double>, in slab: Slab,
                                  translations: [SIMD3<Double>], wavelength: Double, gMax: Double,
                                  limit: Double) -> SIMD3<Int>? {
        let inPlane = frequency.x * frequency.x + frequency.y * frequency.y
        let largest = gMax * gMax * (1 + 1e-12)
        let depth = slab.period
        let last = Int((max(0, largest - inPlane).squareRoot() * depth).rounded(.down))
        var best: (error: Double, hkl: SIMD3<Int>)?
        for uz in -last...last {
            let gz = -Double(uz) / depth
            let error = abs(-gz - wavelength * (inPlane + gz * gz) / 2)
            guard error <= limit, error < best?.error ?? .infinity,
                  let hkl = Self.hkl(atBoxFrequency: SIMD3(ux, uy, uz), of: slab.unit),
                  Self.isReflection(hkl, translations: translations) else { continue }
            best = (error, hkl)
        }
        return best?.hkl
    }

    /// The beams of the cutoff pattern on `grid` that are reflections of the lattice, named by `naming`, by |g| in the
    /// pattern (rounded to 1e−9 1/Å) and then by hkl.
    static func beams(of slab: Slab, on grid: Grid, wavelength: Double, naming: Naming) -> [Beam] {
        let translations = latticeTranslations(of: slab.unit)
        let zone = zoneAxis(of: slab.unit)
        let size = Antialias.cutoffPatternSize(on: grid)
        let lx = grid.extentX, ly = grid.extentY
        let gMax = max(Double((size.nx - 1) / 2) / lx, Double((size.ny - 1) / 2) / ly)
        var found: [(key: Double, beam: Beam)] = []
        for px in -(size.nx / 2)...(size.nx / 2) {
            for py in -(size.ny / 2)...(size.ny / 2) {
                let gx = Double(px) / lx, gy = Double(py) / ly
                let g = (gx * gx + gy * gy).squareRoot()
                guard g <= gMax * (1 + 1e-12) else { continue }
                let reflection: SIMD3<Int>?
                switch naming {
                case .zeroOrderZone:
                    reflection = Self.hkl(atFrequencyIndex: SIMD2(px, py), in: slab).flatMap {
                        Self.isReflection($0, translations: translations) ? $0 : nil
                    }
                case .smallestExcitationError(let limit):
                    guard px % slab.repeats.x == 0, py % slab.repeats.y == 0 else { continue }
                    reflection = nearestReflection(px / slab.repeats.x, py / slab.repeats.y, SIMD2(gx, gy), in: slab,
                                                   translations: translations, wavelength: wavelength, gMax: gMax,
                                                   limit: limit ?? wavelength * gMax)
                }
                guard let reflection else { continue }
                let key = (g * 1e9).rounded(.toNearestOrEven)
                let beam = Beam(hkl: reflection, index: SIMD2(px, py), spatialFrequency: SIMD2(gx, gy),
                                laueZone: dot(zone, reflection))
                found.append((key: key, beam: beam))
            }
        }
        found.sort { l, r in
            if l.key != r.key { return l.key < r.key }
            if l.beam.hkl.x != r.beam.hkl.x { return l.beam.hkl.x < r.beam.hkl.x }
            if l.beam.hkl.y != r.beam.hkl.y { return l.beam.hkl.y < r.beam.hkl.y }
            return l.beam.hkl.z < r.beam.hkl.z
        }
        return found.map(\.beam)
    }

    static func wrap(_ i: Int, _ n: Int) -> Int {
        let w = i % n
        return w < 0 ? w + n : w
    }

    static func dot(_ a: SIMD3<Int>, _ b: SIMD3<Int>) -> Int {
        a.x * b.x + a.y * b.y + a.z * b.z
    }

    static func cross(_ a: SIMD3<Int>, _ b: SIMD3<Int>) -> SIMD3<Int> {
        let x = a.y * b.z - a.z * b.y
        let y = a.z * b.x - a.x * b.z
        let z = a.x * b.y - a.y * b.x
        return SIMD3(x, y, z)
    }
}
