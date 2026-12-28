//
//  STEMRunTests.swift
//  Role: a STEM scan that stops and continues: a cancelled run keeps its finished positions and configurations, a
//        continued run equals an uninterrupted one bit for bit on the CPU, progress counts positions and configurations
//        and reaches 1, and a handler changes no number. A paused run builds each potential once and equals one that ran
//        through, whichever of its copies goes on (SimulatoKit#134).
//

import Testing
import SimulatoCore
import SimulatoDetector
import SimulatoKitTestSupport
import SimulatoMultislice
import SimulatoProbe

@Suite("STEM run: stop and continue")
struct STEMRunTests {
    /// Three frozen-phonon configurations of Al 2 x 2 x 2 on 32², a 3 x 3 scan, a bright-field and an annular detector.
    static func setup() throws -> (Probe, [Potential], GridScan, [any Detector]) {
        let structure = try aluminiumStructure(cells: (2, 2, 2))
        let phonons = try FrozenPhonons(structure: structure, sigmas: [13: 0.1], configurations: 3, seed: 7)
        let potentials = try phonons.lazyPotentials(nx: 32, ny: 32, sliceThickness: 2.025)
        let probe = try Probe(beam: ElectronBeam(energy: 200e3), grid: potentials[0].grid,
                              aperture: Aperture(semiangleCutoff: 20))
        let scan = try GridScan(start: SIMD2(0, 0), end: SIMD2(4.05, 4.05), nx: 3, ny: 3)
        let detectors: [any Detector] = [try AnnularDetector(inner: 0, outer: 20), try AnnularDetector(inner: 25, outer: 45)]
        return (probe, potentials, scan, detectors)
    }

    static let twoThreads = ExecutionOptions(maximumCPUThreads: 2, progressInterval: .zero)

    /// Runs `run` in a task that cancels itself at the first progress call `stop` accepts; returns the run as it stopped.
    static func stopped(_ run: STEMRun, at stop: @escaping @Sendable (SimulationProgress) -> Bool) async throws -> STEMRun {
        let task = Task {
            var r = run
            do {
                _ = try r.run { p in if stop(p) { withUnsafeCurrentTask { $0?.cancel() } } }
                Issue.record("the run was not cancelled")
            } catch is CancellationError {}
            return r
        }
        return try await task.value
    }

    @Test func aContinuedRunEqualsAnUninterruptedOne() async throws {
        let (probe, potentials, scan, detectors) = try Self.setup()
        let whole = try STEM.scan(probe: probe, potentials: potentials, scan: scan, detectors: detectors)
        let fresh = try STEMRun(probe: probe, potentials: potentials, scan: scan, detectors: detectors,
                                options: Self.twoThreads)
        // Stopped in configuration 1 after two rounds of two positions.
        var run = try await Self.stopped(fresh) { $0.stage == .scanning && $0.configuration == 1 && $0.completed == 4 }
        #expect(run.completedConfigurations == 1 && run.completedPositions == 4 && !run.isComplete)
        // The partial measurement: two configurations' mean at the first four positions, one configuration's elsewhere.
        let partial = run.measurements()
        #expect(partial.count == 2 && partial[0].values.allSatisfy { $0 > 0 })
        // Stopped again in configuration 2, then continued to the end.
        run = try await Self.stopped(run) { $0.stage == .scanning && $0.configuration == 2 && $0.completed == 2 }
        #expect(run.completedConfigurations == 2 && run.completedPositions == 2)
        let log = ProgressLog()
        let continued = try run.run(progress: log.handler)
        #expect(run.isComplete && run.completedPositions == 0)
        for (a, b) in zip(continued, whole) {
            #expect(a.values == b.values && a.scanShape == b.scanShape && a.valueShape == b.valueShape)
        }
        #expect(run.measurements().map(\.values) == whole.map(\.values))
        // The continued run's progress picks up where it stopped and reaches 1.
        let fractions = log.all.compactMap(\.fraction)
        #expect(fractions.first! >= (2 * 9 + 2) / 27.0 && fractions.last == 1)
        #expect(zip(fractions, fractions.dropFirst()).allSatisfy { $0 <= $1 })
        // A finished run has nothing left to do.
        let again = try run.run()
        #expect(again.map(\.values) == whole.map(\.values))
    }

    @Test func aStoppedStaticScanKeepsItsFinishedPositions() async throws {
        let (probe, potentials, scan, detectors) = try Self.setup()
        let single = [potentials[0]]
        let whole = try STEM.scan(probe: probe, potentials: single, scan: scan, detectors: detectors)
        let fresh = try STEMRun(probe: probe, potentials: single, scan: scan, detectors: detectors, options: Self.twoThreads)
        let run = try await Self.stopped(fresh) { $0.stage == .scanning && $0.completed == 6 }
        #expect(run.completedConfigurations == 0 && run.completedPositions == 6)
        for (a, b) in zip(run.measurements(), whole) {
            #expect(Array(a.values[0..<6]) == Array(b.values[0..<6]), "finished positions are final")
            #expect(a.values[6...].allSatisfy { $0 == 0 }, "unfinished positions are empty")
        }
    }

    @Test func progressCountsPositionsAndConfigurations() throws {
        let (probe, potentials, scan, detectors) = try Self.setup()
        let plain = try STEM.scan(probe: probe, potentials: potentials.map { try $0.build() }, scan: scan, detectors: detectors)
        let log = ProgressLog()
        let reported = try STEM.scan(probe: probe, potentials: potentials.map { try $0.build() }, scan: scan,
                                     detectors: detectors, options: Self.twoThreads, progress: log.handler)
        #expect(plain.map(\.values) == reported.map(\.values))
        let calls = log.all
        // Per configuration: preparing (no fraction), then the rounds 2, 4, 6, 8, 9.
        #expect(calls.count == 3 * 6)
        for k in 0..<3 {
            let part = Array(calls[(6 * k)..<(6 * k + 6)])
            #expect(part[0].stage == .preparing && part[0].fraction == nil && part[0].configuration == k)
            #expect(part.dropFirst().map(\.completed) == [2, 4, 6, 8, 9])
            #expect(part.allSatisfy { $0.configurationCount == 3 && $0.total == 9 && $0.unit == .positions })
        }
        #expect(calls.last?.fraction == 1)
        // One potential: no configuration in the progress.
        let one = ProgressLog()
        _ = try STEM.scan(probe: probe, potentials: [potentials[0]], scan: scan, detectors: detectors,
                          options: Self.twoThreads, progress: one.handler)
        #expect(one.all.allSatisfy { $0.configuration == nil && $0.configurationCount == nil })
    }

    /// Advances `run` one round (or Metal batch) at a time until it is complete; the pauses it took.
    static func finishInSteps(_ run: inout STEMRun) throws -> Int {
        var pauses = 0
        while !run.isComplete {
            let before = (run.completedConfigurations, run.completedPositions)
            try run.advance(pausingWhen: { _ in true })
            try #require(before != (run.completedConfigurations, run.completedPositions), "a step finishes at least a round")
            if !run.isComplete { pauses += 1 }
        }
        return pauses
    }

    @Test(arguments: [false, true])
    func aRunPausedAfterEveryRoundEqualsOneThatRanThrough(built: Bool) throws {
        let (probe, lazy, scan, detectors) = try Self.setup()
        func fresh() throws -> STEMRun {
            built ? try STEMRun(probe: probe, potentials: lazy.map { try $0.build() }, scan: scan, detectors: detectors,
                                options: Self.twoThreads)
                : try STEMRun(probe: probe, potentials: lazy, scan: scan, detectors: detectors, options: Self.twoThreads)
        }
        var through = try fresh(), paused = try fresh()
        let (whole, once) = try PreparedOnceTests.counting { try through.run() }
        let (pauses, counter) = try PreparedOnceTests.counting { try Self.finishInSteps(&paused) }
        // Nine positions, two threads: five rounds in each of three configurations, the last of which ends the run.
        #expect(pauses == 14)
        #expect(paused.measurements().map(\.values) == whole.map(\.values))
        // One preparation per configuration and one probe, as in one go.
        #expect(counter.preparationCount == 3 && once.preparationCount == 3)
        #expect(counter.slicePotentialCount == once.slicePotentialCount && counter.transmissionCount == once.transmissionCount)
        #expect(counter.probeSpectrumCount == 1 && counter.fftPlanCount == once.fftPlanCount)
        // Every probe is built once: a pause drops none of those made ahead.
        #expect(once.probeCount == 27 && counter.probeCount == 27)
        // Complete, it has nothing left: no work, no pause asked for.
        try paused.advance(pausingWhen: { _ in Issue.record("nothing to pause"); return true })
        #expect(paused.measurements().map(\.values) == whole.map(\.values))
    }

    @Test func aPauseStopsWhereItIsAskedAndReportsOnlyWhatItPrepares() throws {
        let (probe, potentials, scan, detectors) = try Self.setup()
        var run = try STEMRun(probe: probe, potentials: potentials, scan: scan, detectors: detectors, options: Self.twoThreads)
        try run.advance(pausingWhen: { $0.configuration == 1 && $0.completed == 4 })
        #expect(run.completedConfigurations == 1 && run.completedPositions == 4)
        // Its potential is kept, so it does not prepare again until the next configuration.
        let log = ProgressLog()
        try run.advance(pausingWhen: { $0.configuration == 2 }, progress: log.handler)
        #expect(log.all.map(\.stage) == [.scanning, .scanning, .scanning, .preparing, .scanning])
        // A pause on a configuration's last round leaves the next one to start.
        try run.advance(pausingWhen: { $0.completed == $0.total })
        #expect(run.isComplete)
        #expect(try run.run().map(\.values)
                == STEM.scan(probe: probe, potentials: potentials, scan: scan, detectors: detectors).map(\.values))
    }

    /// Copies of a paused run share what it kept: the first to go on takes it, the other builds its own, and both end equal,
    /// also side by side. A released or cancelled run builds again.
    @Test func copiesOfAPausedRunGoOnApart() async throws {
        let (probe, potentials, scan, detectors) = try Self.setup()
        let whole = try STEM.scan(probe: probe, potentials: potentials, scan: scan, detectors: detectors)
        func paused() throws -> STEMRun {
            var run = try STEMRun(probe: probe, potentials: potentials, scan: scan, detectors: detectors, options: Self.twoThreads)
            try run.advance(pausingWhen: { $0.completed == 4 })
            return run
        }
        let shared = try paused()
        let ends = try await withThrowingTaskGroup(of: [[Double]].self) { group in
            for _ in 0..<4 {
                group.addTask {
                    var copy = shared
                    return try copy.run().map(\.values)
                }
            }
            return try await group.reduce(into: []) { $0.append($1) }
        }
        #expect(ends.count == 4 && ends.allSatisfy { $0 == whole.map(\.values) })

        // The first copy prepares the two configurations left, the second the one under way too.
        let run = try paused()
        var first = run, second = run
        #expect(try PreparedOnceTests.counting { try first.run() }.1.preparationCount == 2)
        #expect(try PreparedOnceTests.counting { try second.run() }.1.preparationCount == 3)

        var released = try paused()
        released.releasePreparation()
        let (values, counter) = try PreparedOnceTests.counting { try released.run() }
        #expect(counter.preparationCount == 3 && values.map(\.values) == whole.map(\.values))

        // A cancel during the pause frees what was kept: the next call prepares all three.
        let interrupted = try await Task {
            var run = try paused()
            withUnsafeCurrentTask { $0?.cancel() }
            #expect(throws: CancellationError.self) { try run.run() }
            return run
        }.value
        var goesOn = interrupted
        #expect(try PreparedOnceTests.counting { try goesOn.run() }.1.preparationCount == 3)

        // A cancel after a pause keeps the finished positions, as in a run that never paused.
        var cancelled = try await Self.stopped(try paused()) { $0.stage == .scanning && $0.completed == 8 }
        #expect(cancelled.completedConfigurations == 0 && cancelled.completedPositions == 8)
        #expect(try cancelled.run().map(\.values) == whole.map(\.values))
    }

    @Test(.enabled(if: Multislice.metalIsAvailable, "no Metal device"))
    func aMetalRunPausedAfterEveryBatchEqualsOneThatRanThrough() throws {
        let (probe, potentials, scan, detectors) = try Self.setup()
        // Batches of two positions (a 32² wave costs 32 · 32 · 24 bytes): five in each configuration.
        let options = ExecutionOptions(metalBatchBytes: 2 * 32 * 32 * 24, progressInterval: .zero)
        var through = try STEMRun(probe: probe, potentials: potentials, scan: scan, detectors: detectors, backend: .metal,
                                  options: options)
        var paused = through
        let (whole, once) = try PreparedOnceTests.counting { try through.run() }
        let (pauses, counter) = try PreparedOnceTests.counting { try Self.finishInSteps(&paused) }
        #expect(pauses == 14)
        #expect(counter.preparationCount == 3 && once.preparationCount == 3)
        #expect(counter.probeSpectrumCount == 1 && counter.deviceWaitCount == once.deviceWaitCount)
        for (a, b) in zip(paused.measurements(), whole) {
            let bound = MetalAccuracy.registered.detectorBound(imageMaximum: b.values.max() ?? 0)
            #expect(zip(a.values, b.values).allSatisfy { abs($0 - $1) <= bound })
        }
    }
}
