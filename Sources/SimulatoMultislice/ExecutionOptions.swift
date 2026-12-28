//
//  ExecutionOptions.swift
//  Role: the execution choices of both backends as parameters: every default is the value the kit was validated
//        with, so `.standard` reproduces every tested number bit for bit; and the tested agreement of `.metal` with
//        `.cpu` as a public value (`MetalAccuracy.registered`).
//

/// How a remainder batch is shaped on Metal.
public enum MetalBatchShapes: Sendable, Hashable {
    /// Rounded up to a power of two (at most the batch size), the extra waves zero and not read: a run compiles a few
    /// shapes. The default.
    case powersOfTwo
    /// Exactly the remainder: one compiled shape per distinct batch size.
    case exact
}

/// How `Multislice.run`, `Multislice.runBatch` and `STEM.scan` execute, and how often they report progress. Every count is at least 1 (a smaller value, set in
/// the initialiser or later, is raised to 1). None of these choices changes a `.cpu` number;
/// on `.metal`, batch sizes and shapes change rounding only (within `MetalAccuracy.registered`), the renormalisation
/// changes the agreement (see `metalRenormalization`).
public struct ExecutionOptions: Sendable, Hashable {
    /// At most this many threads for a CPU batch or scan (default 8); each thread runs whole positions, bit for bit as a
    /// sequential run.
    public var maximumCPUThreads: Int { didSet { maximumCPUThreads = max(1, maximumCPUThreads) } }
    /// The bytes of waves one Metal batch may hold (default 512 MiB; a wave costs nx · ny · 24 bytes).
    public var metalBatchBytes: Int { didSet { metalBatchBytes = max(1, metalBatchBytes) } }
    /// The bytes of probes and exit waves a CPU scan may hold at once (default 256 MiB; a position costs nx · ny · 32 bytes).
    /// A scan of detector values holds one position per thread, fewer only when they do not fit.
    public var scanChunkBytes: Int { didSet { scanChunkBytes = max(1, scanChunkBytes) } }
    /// Rescale each Metal step to the device-measured Parseval energies (default on).
    public var metalRenormalization: Bool
    /// The compiled Metal executables kept, least recently used dropped first (default 12; each holds device memory).
    public var metalExecutableCacheLimit: Int { didSet { metalExecutableCacheLimit = max(1, metalExecutableCacheLimit) } }
    /// How a remainder batch is shaped on Metal (default `.powersOfTwo`).
    public var metalBatchShapes: MetalBatchShapes
    /// The bytes of transmission functions a Metal run may keep on the device for slices that repeat (default 1 GiB; a
    /// distinct slice costs nx · ny · 8 bytes; 0 builds every slice's transmission in each step, as before #122). A run
    /// with more distinct slices than fit builds them in each step. A negative value is raised to zero.
    public var metalTransmissionCacheBytes: Int { didSet { metalTransmissionCacheBytes = max(0, metalTransmissionCacheBytes) } }
    /// The shortest time between two progress calls (default 0.1 s: at most ten calls a second; zero reports every chunk).
    /// A negative value is raised to zero.
    public var progressInterval: Duration { didSet { progressInterval = max(.zero, progressInterval) } }

    public init(maximumCPUThreads: Int = 8, metalBatchBytes: Int = 512 << 20, scanChunkBytes: Int = 256 << 20,
                metalRenormalization: Bool = true, metalExecutableCacheLimit: Int = 12,
                metalBatchShapes: MetalBatchShapes = .powersOfTwo, metalTransmissionCacheBytes: Int = 1 << 30,
                progressInterval: Duration = .milliseconds(100)) {
        self.maximumCPUThreads = max(1, maximumCPUThreads)
        self.metalBatchBytes = max(1, metalBatchBytes)
        self.scanChunkBytes = max(1, scanChunkBytes)
        self.metalRenormalization = metalRenormalization
        self.metalExecutableCacheLimit = max(1, metalExecutableCacheLimit)
        self.metalBatchShapes = metalBatchShapes
        self.metalTransmissionCacheBytes = max(0, metalTransmissionCacheBytes)
        self.progressInterval = max(.zero, progressInterval)
    }

    /// The defaults the kit was validated with.
    public static let standard = ExecutionOptions()
}

/// The agreement of `.metal` (float32) with `.cpu` (float64) the kit tests, relative to the array's largest magnitude
/// (`docs/parity.md`, Backends). Detector values are bounded relative to the larger of the image's maximum and
/// `detectorFloor` × the incident intensity: signals far below 1e−5 of the incident intensity sit at float32's floor
/// (`detectorBound(imageMaximum:incidentIntensity:)`).
public struct MetalAccuracy: Sendable, Hashable {
    /// Exit waves, ×max |ψ|.
    public var wave: Double
    /// Intensities |ψ|², ×max.
    public var intensity: Double
    /// Diffraction patterns, ×max.
    public var pattern: Double
    /// Detector values over a scan, × max(the image's max, `detectorFloor` × the incident intensity).
    public var detector: Double
    /// The floor of a detector bound, as a fraction of the incident intensity (Σ|Ψ(k)|², 1 for a probe).
    public var detectorFloor: Double
    /// Σ|ψ|², relative, per slice.
    public var totalIntensityPerSlice: Double
    /// The bounds hold up to this many slices.
    public var sliceLimit: Int
    /// And on grids up to this many points per side.
    public var gridLimit: Int

    public init(wave: Double = 1e-4, intensity: Double = 2e-4, pattern: Double = 2e-4, detector: Double = 2e-4,
                detectorFloor: Double = 1e-5, totalIntensityPerSlice: Double = 1.5e-6, sliceLimit: Int = 100,
                gridLimit: Int = 1024) {
        self.wave = wave
        self.intensity = intensity
        self.pattern = pattern
        self.detector = detector
        self.detectorFloor = detectorFloor
        self.totalIntensityPerSlice = totalIntensityPerSlice
        self.sliceLimit = sliceLimit
        self.gridLimit = gridLimit
    }

    /// Whether a Metal run on an nx × ny grid through `slices` slices lies inside the bounds' tested range (`gridLimit`
    /// points per side, `sliceLimit` slices). The kit runs beyond it too, outside the tested tolerance: the caller decides
    /// whether to say so (a chip in the app) or to run `.cpu`.
    public func covers(nx: Int, ny: Int, slices: Int) -> Bool {
        max(nx, ny) <= gridLimit && slices <= sliceLimit
    }

    /// The largest difference allowed between a Metal and a CPU detector image: `detector` × max(`imageMaximum`,
    /// `detectorFloor` × `incidentIntensity`).
    public func detectorBound(imageMaximum: Double, incidentIntensity: Double = 1) -> Double {
        detector * max(imageMaximum, detectorFloor * incidentIntensity)
    }

    /// The registered bounds.
    public static let registered = MetalAccuracy()
}
