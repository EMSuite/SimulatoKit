//
//  BeamNamingPinsTests.swift
//  Role: `BeamIntensities` named by the smallest excitation error against abTEM 1.0.10 `index_diffraction_spots` at its
//        defaults (tools/pins/beam-naming/pins.py, SimulatoKit#147): Si [001], [111] and [110], Fe [001], Mg [0001] and
//        WS2 [100] on patterns that reach the higher-order Laue zone rings. The hkl sets and the zone orders exact,
//        every intensity within 1e-10 of the incident beam (the kit's exit-wave pin), and the zero-order names of the
//        same waves unchanged.
//

import Foundation
import Testing
import SimulatoCore
import SimulatoMultislice

enum BeamNamingPins {
    struct File: Decodable {
        struct Structure: Decodable {
            let cell: [[Double]]
            let sites: [[Double]]
        }
        struct Entry: Decodable {
            let structure: String
            let zone: [Int]
            let energy: Double
            let supercell: [[Int]]
            let periods: [Int]
            let slices_per_period: Int
            let gpts: [Int]
            let hkl: [[Int]]
            let orders: [Int]
            let intensities: [[Double]]
        }
        let slice_thickness: Double
        let structures: [String: Structure]
        let cases: [Entry]
    }

    static let file: File = {
        let url = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
            .appendingPathComponent("Fixtures").appendingPathComponent("beam-naming-pins.json")
        return try! JSONDecoder().decode(File.self, from: Data(contentsOf: url))
    }()
}

@Suite("Beam names at abTEM's defaults")
struct BeamNamingPinsTests {
    struct Case: Sendable, CustomTestStringConvertible {
        static let all = BeamNamingPins.file.cases.indices.map(Case.init)
        let index: Int
        var testDescription: String {
            let c = BeamNamingPins.file.cases[index]
            return "\(c.structure) \(c.zone) \(Int(c.energy / 1e3)) kV"
        }
    }

    @Test(arguments: Case.all)
    func beamsCarryTheNamesAbTEMGivesAtItsDefaults(c: Case) throws {
        let pin = BeamNamingPins.file.cases[c.index]
        let s = try #require(BeamNamingPins.file.structures[pin.structure])
        let rows = s.cell.map { SIMD3($0[0], $0[1], $0[2]) }
        let crystal = try CrystalCell(a: rows[0], b: rows[1], c: rows[2], sites: s.sites.map {
            CrystalCell.Site(atomicNumber: Int($0[0]), fractional: SIMD3($0[1], $0[2], $0[3]))
        })
        let zone = SIMD3(pin.zone[0], pin.zone[1], pin.zone[2])
        let unit = try SlabBuilder.orthogonalUnit(of: crystal, zoneAxis: zone)
        let slab = try SlabBuilder.slab(of: crystal, zoneAxis: zone,
                                        thickness: unit.structure.box.z * Double(pin.periods.max() ?? 1),
                                        sliceThickness: BeamNamingPins.file.slice_thickness)
        try #require(slab.unit.supercell == pin.supercell.map { SIMD3($0[0], $0[1], $0[2]) })
        let k = slab.sliceThicknesses.count / slab.repeats.z
        try #require(k == pin.slices_per_period)
        let planes = ExitPlanes.afterSlices(pin.periods.map { $0 * k - 1 })
        let potential = try Potential(structure: slab.structure, nx: pin.gpts[0], ny: pin.gpts[1],
                                      sliceThicknesses: slab.sliceThicknesses,
                                      parameterization: .lobato(LobatoParameterization(piConstant: .abTEMFloat32)))
        let waves = try Multislice.run(Waves.planeWave(beam: ElectronBeam(energy: pin.energy), grid: potential.grid),
                                       through: potential, exitPlanes: planes)
        let named = try BeamIntensities(exitWaves: waves, of: slab, exitPlanes: planes, naming: .smallestExcitationError())

        let hkl = pin.hkl.map { SIMD3($0[0], $0[1], $0[2]) }
        #expect(named.beams.count == hkl.count, "\(named.beams.count) beams against \(hkl.count)")
        let got = Set(named.beams.map(\.hkl)), want = Set(hkl)
        #expect(got == want, "not abTEM's: \(got.subtracting(want).prefix(3)), missing: \(want.subtracting(got).prefix(3))")
        var worst = 0.0
        for (j, h) in hkl.enumerated() {
            let b = try #require(named.beamIndex(of: h), "\(h) is no beam")
            #expect(named.beams[b].laueZone == pin.orders[j], "\(h) lies in zone \(named.beams[b].laueZone)")
            for t in pin.intensities.indices { worst = max(worst, abs(named.intensities[t][b] - pin.intensities[t][j])) }
        }
        #expect(worst <= 1e-10, "worst intensity difference \(worst)")
        let higher = zip(named.beams, named.intensities[named.intensities.count - 1]).filter { $0.laueZone != 0 && $1 > 1e-6 }
        #expect(!higher.isEmpty, "the case holds no higher-order beam")

        // The same waves by the zero-order names: a pixel both list has one intensity, and the lookup by hkl still holds.
        let zeroOrder = try BeamIntensities(exitWaves: waves, of: slab, exitPlanes: planes)
        #expect(zeroOrder.beams.allSatisfy { $0.laueZone == 0 })
        let pixels = Dictionary(uniqueKeysWithValues: named.beams.enumerated().map { ($1.index, $0) })
        for (b, beam) in zeroOrder.beams.enumerated() {
            #expect(zeroOrder.beamIndex(of: beam.hkl) == b)
            guard let n = pixels[beam.index] else { continue }
            #expect(zeroOrder.intensities.map { $0[b] } == named.intensities.map { $0[n] }, "\(beam.hkl)")
        }
    }
}
