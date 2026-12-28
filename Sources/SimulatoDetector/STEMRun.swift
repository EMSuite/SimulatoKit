//
//  STEMRun.swift
//  Role: the STEM loop as a value that can stop and continue: configurations outer, positions inner, every finished
//        position added to its detector sums in configuration order, so a run stopped (cancelled) and continued gives
//        the numbers of an uninterrupted run (bit for bit on .cpu, within the registered tolerance on .metal). A run
//        paused between two rounds also keeps what it prepared, so it goes on without building its potential again.
//

import SimulatoCore
import SimulatoMultislice
import SimulatoProbe
import Synchronization

/// A STEM scan that can pause, stop and continue.
///
/// ``run(progress:)`` scans the configurations in order and, within one, the positions in order. When its task is
/// cancelled it throws `CancellationError` within one slice on the CPU (the round of positions under way, one per thread,
/// is dropped) or after the chunk of slices under way on Metal, and keeps every position finished before; calling ``run(progress:)`` again continues from there. The
/// configurations' seeds are fixed by their index (`FrozenPhonons.configurationSeed`), so a continued run equals an
/// uninterrupted one. The run is a value: keep the one that was stopped, and continue that one.
///
/// ``advance(pausingWhen:progress:)`` scans the same way and returns early when asked to pause. A pause drops no position
/// and keeps the potential of the configuration under way, which a cancel frees and a continued run builds again: pause to
/// show the image as it fills or to wait for the user, cancel to stop at once. ``releasePreparation()`` frees what a paused
/// run holds.
public struct STEMRun: Sendable {
    enum Source: Sendable {
        case built([ProjectedPotential])
        case lazy([Potential])
    }

    public let probe: Probe
    let source: Source
    let positions: [SIMD2<Double>]
    /// The scan's shape: one axis for a line scan, two for a grid.
    public let scanShape: [Int]
    let detectors: [any Detector]
    let shapes: [[Int]]
    let counts: [Int]
    public let backend: Backend
    public let options: ExecutionOptions
    /// Per detector, the values of every position summed over the configurations it has finished.
    var sums: [[Double]]
    /// The configurations finished at every position.
    public private(set) var completedConfigurations = 0
    /// The positions finished in the configuration under way (they hold one configuration more than the others).
    public private(set) var completedPositions = 0
    /// What a pause kept for the next call; nil in a run that was not paused.
    private var kept: KeptPreparation?

    /// Through built potentials, one per frozen-phonon configuration (one for a static structure).
    /// - Throws: `SimulatoError.invalidScan` for no potential, a scan whose shape does not hold its positions or whose
    ///   detector sums and positions need more than `memoryLimit` bytes,
    ///   `gridMismatch` for a potential on another grid than the probe, and the detectors' refusals of the grid.
    public init(probe: Probe, potentials: [ProjectedPotential], scan: some ScanPattern, detectors: [any Detector],
                backend: Backend = .cpu, options: ExecutionOptions = .standard,
                memoryLimit: Int = SimulatoMemory.defaultLimit) throws {
        guard !potentials.isEmpty else { throw SimulatoError.invalidScan("no potential") }
        for p in potentials where !p.grid.matches(probe.grid) { throw SimulatoError.gridMismatch }
        try STEM.checkMemory(scan, detectors: detectors, probe: probe, limit: memoryLimit)
        try STEM.checkShape(scan)
        try self.init(probe: probe, source: .built(potentials), scan: scan, detectors: detectors, backend: backend,
                      options: options)
    }

    /// Through unbuilt potentials: on `.cpu` each is built when its configuration starts, on `.metal` each slice is
    /// built on the GPU.
    public init(probe: Probe, potentials: [Potential], scan: some ScanPattern, detectors: [any Detector],
                backend: Backend = .cpu, options: ExecutionOptions = .standard,
                memoryLimit: Int = SimulatoMemory.defaultLimit) throws {
        guard !potentials.isEmpty else { throw SimulatoError.invalidScan("no potential") }
        for p in potentials where !p.grid.matches(probe.grid) { throw SimulatoError.gridMismatch }
        try STEM.checkMemory(scan, detectors: detectors, probe: probe, limit: memoryLimit)
        try STEM.checkShape(scan)
        try self.init(probe: probe, source: .lazy(potentials), scan: scan, detectors: detectors, backend: backend,
                      options: options)
    }

    init(probe: Probe, source: Source, scan: some ScanPattern, detectors: [any Detector], backend: Backend,
         options: ExecutionOptions) throws {
        self.probe = probe
        self.source = source
        positions = scan.positions
        scanShape = scan.shape
        self.detectors = detectors
        let shapes = try detectors.map { try $0.shape(for: probe.grid, beam: probe.beam) }
        self.shapes = shapes
        counts = shapes.map { $0.reduce(1, *) }
        sums = counts.map { [Double](repeating: 0, count: $0 * scan.positions.count) }
        self.backend = backend
        self.options = options
    }

    /// The number of configurations (potentials).
    public var configurationCount: Int {
        switch source {
        case .built(let p): return p.count
        case .lazy(let p): return p.count
        }
    }

    /// The number of scan positions.
    public var positionCount: Int { positions.count }

    /// Whether every configuration is finished.
    public var isComplete: Bool { completedConfigurations == configurationCount }

    /// Each detector's measurement so far: at every position the mean over the configurations finished there (the
    /// positions before ``completedPositions`` include the configuration under way); zero where none is. Complete, it is
    /// the mean over every configuration, as `STEM.scan` returns it.
    public func measurements() -> [ScanMeasurement] {
        (0..<detectors.count).map { d in
            let c = counts[d]
            var values = sums[d]
            for q in 0..<positions.count {
                let n = completedConfigurations + (q < completedPositions ? 1 : 0)
                for i in 0..<c {
                    values[q * c + i] = n > 0 ? values[q * c + i] / Double(n) : 0
                }
            }
            return ScanMeasurement.unchecked(scanShape: scanShape, valueShape: shapes[d], values: values)
        }
    }

    /// Scans what is left and returns ``measurements()``. `progress` gets the stage, the configuration and the positions
    /// done in it, at most once per `options.progressInterval`, never after a cancel.
    /// - Throws: `CancellationError` when the task is cancelled (what was finished is kept: call again to continue); the
    ///   simulation's errors (after one of those the run's sums may hold part of a round: start a new run).
    public mutating func run(progress: SimulationProgressHandler? = nil) throws -> [ScanMeasurement] {
        try advance(pausingWhen: { _ in false }, progress: progress)
        return measurements()
    }

    /// Scans what is left until `pause` returns true or the scan is complete (``isComplete``); read ``measurements()`` for
    /// the result so far and call again to go on. A run paused any number of times gives the numbers of one that ran
    /// through, and builds each configuration's potential once.
    ///
    /// `pause` gets the progress after every round of positions on `.cpu` (one per thread, fewer when
    /// `ExecutionOptions.scanChunkBytes` holds fewer) and after every batch on `.metal`
    /// (`ExecutionOptions.metalBatchBytes`: some seconds for a thick specimen on a large grid; a cancel ends the batch
    /// sooner and drops it). It is called on the thread that runs the scan, however short the time since the last call. To
    /// give an image every second, compare the clock with a deadline in it. `ExecutionOptions.progressInterval` limits the
    /// calls of `progress` within one call of `advance`.
    ///
    /// Between two calls the run holds the potential of the configuration under way made ready: on `.cpu` the built potential
    /// and its transmission functions; on `.metal`, on the GPU, its transmission functions or, where those are not cached
    /// (`ExecutionOptions.metalTransmissionCacheBytes`), its slices.
    /// Copies of a paused run share them: the first to go on takes them, another builds its own.
    /// - Throws: as ``run(progress:)``.
    public mutating func advance(pausingWhen pause: (SimulationProgress) -> Bool,
                                 progress: SimulationProgressHandler? = nil) throws {
        guard !isComplete else { return }
        // Out of the run while it scans: a cancel (one that came during the pause too) or an error frees it.
        var preparation = kept?.take() ?? Preparation()
        kept = nil
        try Task.checkCancellation()
        var reporter = SimulationProgressReporter(progress, interval: options.progressInterval)
        while !isComplete {
            if preparation.potential == nil {
                reporter.report(snapshot(.preparing, slicesDone: 0, slices: 1, fractionKnown: false))
            }
            try Task.checkCancellation()
            let paused: Bool
            switch backend {
            case .cpu: paused = try cpuConfiguration(&reporter, &preparation, pausingWhen: pause)
            case .metal: paused = try metalConfiguration(&reporter, &preparation, pausingWhen: pause)
            }
            if completedPositions == positions.count {
                completedConfigurations += 1
                completedPositions = 0
                preparation.potential = nil
            }
            if paused {
                if !isComplete { kept = KeptPreparation(preparation) }
                return
            }
        }
    }

    /// Frees what a paused run made and holds, for every copy of it: the transmission functions of its configuration, the
    /// FFT plans, and the potential when the run built it (one passed in built stays the run's). For a scan that waits while
    /// something else needs the memory: it goes on from where it paused and makes them again.
    public mutating func releasePreparation() {
        _ = kept?.take()
        kept = nil
    }

    /// The progress now, with `slicesDone` of `slices` of the next positions' batch propagated.
    func snapshot(_ stage: SimulationProgress.Stage, slicesDone: Int = 0, slices: Int = 1, batch: Int = 0,
                fractionKnown: Bool = true) -> SimulationProgress {
        let k = configurationCount, p = positions.count
        let partial = Double(batch) * Double(min(slicesDone, slices)) / Double(max(1, slices))
        let done = Double(completedConfigurations) * Double(p) + Double(completedPositions) + partial
        let whole = Double(k) * Double(p)
        return SimulationProgress(stage: stage, completed: completedPositions, total: p, unit: .positions,
                                  fraction: fractionKnown ? (whole > 0 ? done / whole : 1) : nil,
                                  configuration: k > 1 ? completedConfigurations : nil,
                                  configurationCount: k > 1 ? k : nil)
    }

    /// The potential of the configuration under way made ready: on `.cpu` its transmission functions (with `workspace`'s FFT
    /// plans and propagators when it was made for the same grid, so reuse never changes a bit), on `.metal` on the GPU.
    func preparedPotential(workspace: CPUWorkspace?) throws -> PreparedBatch {
        switch source {
        case .built(let p):
            return try Multislice.prepareBatch(p[completedConfigurations], beam: probe.beam, tilt: probe.tilt,
                                               backend: backend, options: options, workspace: workspace)
        case .lazy(let p):
            return try Multislice.prepareBatch(p[completedConfigurations], beam: probe.beam, tilt: probe.tilt,
                                               backend: backend, options: options, workspace: workspace)
        }
    }

    /// What is left of one configuration on the CPU, until its end or a round after which `pause` returns true (then the
    /// result is true).
    mutating func cpuConfiguration(_ reporter: inout SimulationProgressReporter, _ preparation: inout Preparation,
                                   pausingWhen pause: (SimulationProgress) -> Bool) throws -> Bool {
        let builder = try preparation.builder ?? ProbeBuilder(probe)
        preparation.builder = builder
        let prepared = try preparation.potential ?? preparedPotential(workspace: preparation.workspace)
        preparation.potential = prepared
        preparation.workspace = prepared.workspace
        // The probes of one round are built at a time (fewer when `options.scanChunkBytes` holds fewer, 7 MB each at 480²
        // with its exit wave), so a pause after the round drops none that the next call would build again.
        let chunk = max(1, min(Multislice.cpuWorkers(options.maximumCPUThreads),
                               options.scanChunkBytes / (probe.grid.count * 16 * 2)))
        let positions = positions, detectors = detectors, counts = counts
        var sums: [[Double]] = []
        swap(&sums, &self.sums)
        defer { swap(&sums, &self.sums) }
        var paused = false
        while !paused, completedPositions < positions.count {
            let first = completedPositions
            let incidents = try (first..<min(first + chunk, positions.count)).map { try builder.build(at: positions[$0]) }
            try Multislice.forEachCPURound(incidents, prepared: prepared, threads: options.maximumCPUThreads) { base, waves in
                for (offset, exit) in waves.enumerated() {
                    try STEM.accumulate(DiffractionIntensity(exit), at: first + base + offset, detectors, counts, &sums)
                }
                completedPositions = first + base + waves.count
                reporter.report(snapshot(.scanning))
            }
            paused = pause(snapshot(.scanning))
        }
        return paused
    }

    /// The same on Metal, a batch of positions where the CPU has a round.
    mutating func metalConfiguration(_ reporter: inout SimulationProgressReporter, _ preparation: inout Preparation,
                                     pausingWhen pause: (SimulationProgress) -> Bool) throws -> Bool {
        let start = completedPositions
        let remaining = positions.count - start
        guard remaining > 0 else { return false }
        let spectrum = preparation.spectrum ?? probe.centredSpectrum()
        preparation.spectrum = spectrum
        let prepared = try preparation.potential ?? preparedPotential(workspace: nil)
        preparation.potential = prepared
        let slices = prepared.sliceCount
        let probe = probe, positions = positions, detectors = detectors, counts = counts
        var sums: [[Double]] = []
        swap(&sums, &self.sums)
        defer { swap(&sums, &self.sums) }
        var paused = false
        try Multislice.metalScanIntensities(
            spectrum: spectrum, positions: remaining, ramps: { try probe.shiftRamps(at: positions[start + $0]) },
            prepared: prepared, options: options,
            afterChunk: { _, done, used in
                reporter.report(snapshot(.scanning, slicesDone: done, slices: slices, batch: done < slices ? used : 0))
            },
            afterBatch: { _ in
                paused = pause(snapshot(.scanning))
                return !paused
            },
            deliver: { q, values in
                let intensity = DiffractionIntensity.unchecked(grid: probe.grid, beam: probe.beam, values: values)
                try STEM.accumulate(intensity, at: start + q, detectors, counts, &sums)
                completedPositions = start + q + 1
            })
        return paused
    }
}

/// What a scan makes once and reuses. The probe's spectrum (`builder` on `.cpu`, `spectrum` on `.metal`), the FFT plans and
/// the propagators serve every configuration (#61); `potential` is the configuration's under way.
///
/// Unchecked: the FFT plans are for one thread at a time, and one run at a time holds a preparation (`KeptPreparation`).
struct Preparation: @unchecked Sendable {
    var builder: ProbeBuilder?
    var workspace: CPUWorkspace?
    var spectrum: ComplexField?
    var potential: PreparedBatch?
}

/// The preparation a paused run left, shared by the run's copies and handed to the first that asks: the others find none, so
/// two copies that go on at once never use the same FFT plans.
final class KeptPreparation: Sendable {
    private let preparation: Mutex<Preparation?>

    init(_ preparation: Preparation) {
        self.preparation = Mutex(preparation)
    }

    func take() -> Preparation? {
        preparation.withLock { held in
            defer { held = nil }
            return held
        }
    }
}
