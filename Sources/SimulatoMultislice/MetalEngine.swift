//
//  MetalEngine.swift
//  Role: the Metal path on the GPU end to end: one compiled MPSGraph executable per step and shape, encoded once
//        per slice into a command buffer committed per chunk of about 50 to 150 ms (and at each requested exit plane),
//        the engine lock held per chunk and cancellation checked between chunks; the projected
//        potential built in the step from host-merged bilinear deltas and per-element kernels (for a `Potential`), or
//        the transmission built from an uploaded float32 V (for a `ProjectedPotential`); the wave kept on the device in
//        two ping-pong buffers; probes and diffraction intensities for scans on the GPU. Float32 throughout on the
//        device; every array the step multiplies by (kernels, aperture, propagators, the probe's spectrum and shift
//        ramps) is computed on the host in float64 by the CPU path's code and cast once.
//

import Accelerate
import Foundation
import Metal
import MetalPerformanceShaders
import MetalPerformanceShadersGraph
import Synchronization
import SimulatoCore

/// What the Metal path computes per slice: from atoms (a `Potential`) or from a built V (a `ProjectedPotential`).
/// The sizes the Metal path can address, checked before any buffer is made.
package enum MetalLimits {
    /// The bytes of a tensor of `shape` with `elementBytes` per element; nil when the product overflows an `Int`.
    package static func tensorBytes(_ shape: [Int], elementBytes: Int) -> Int? {
        var bytes = elementBytes
        for n in shape {
            guard n >= 0 else { return nil }
            let (r, overflow) = bytes.multipliedReportingOverflow(by: n)
            if overflow { return nil }
            bytes = r
        }
        return bytes
    }

    /// Whether the GPU potential's scatter indices, up to `elements` × `points`, fit an `Int32`.
    package static func scatterIndexFits(elements: Int, points: Int) -> Bool {
        elements >= 0 && points >= 0 && (points == 0 || elements <= Int(Int32.max) / points)
    }
}

enum MetalSliceSource: Hashable {
    /// Each step builds V from the atoms, then the transmission.
    case atoms(elements: Int, contributions: Int)
    /// Each step takes uploaded V, then builds the transmission.
    case values
    /// Each step takes a transmission made once per distinct slice at preparation (#122).
    case transmissions
}

/// A compiled executable with its feeds in the executable's order.
final class MetalExecutable: @unchecked Sendable {
    let executable: MPSGraphExecutable
    let feeds: [MPSGraphTensor]

    init(_ graph: MPSGraph, device: MPSGraphDevice, feeds: [(MPSGraphTensor, [Int], MPSDataType)],
         targets: [MPSGraphTensor]) {
        var shaped: [MPSGraphTensor: MPSGraphShapedType] = [:]
        for (t, shape, type) in feeds {
            shaped[t] = MPSGraphShapedType(shape: shape.map { NSNumber(value: $0) }, dataType: type)
        }
        executable = graph.compile(with: device, feeds: shaped, targetTensors: targets, targetOperations: nil,
                                   compilationDescriptor: nil)
        self.feeds = executable.feedTensors ?? feeds.map(\.0)
    }

    /// The inputs in the executable's order.
    func inputs(_ map: [MPSGraphTensor: MPSGraphTensorData]) -> [MPSGraphTensorData] { feeds.map { map[$0]! } }
}

/// The device, its queue and the compiled executables, shared by every Metal run in the process.
final class MetalEngine: @unchecked Sendable {
    let device: any MTLDevice
    let queue: any MTLCommandQueue
    let graphDevice: MPSGraphDevice
    /// One chunk of Metal work at a time (the executables and the queue are shared); runs take it per chunk, so two runs
    /// interleave between chunks. Recursive, so a test can hold it around a run.
    let runLock = NSRecursiveLock()
    /// The compiled executables, least recently used first; at most the caller's `metalExecutableCacheLimit` (each holds
    /// device memory: about 240 MB at 1024² for a batch of 21; an unbounded cache grew to 2.9 GB over twelve batch sizes).
    private let cache = Mutex<[(key: String, step: MetalStep)]>([])
    /// The largest `currentAllocatedSize` seen at a commit since the last reset.
    let peak = Mutex<Int>(0)

    /// `body` with the run lock held.
    func locked<T>(_ body: () throws -> T) rethrows -> T {
        runLock.lock()
        defer { runLock.unlock() }
        return try body()
    }

    func notePeak() {
        let now = device.currentAllocatedSize
        peak.withLock { $0 = max($0, now) }
    }

    static let shared: MetalEngine? = MetalEngine()

    private init?() {
        #if targetEnvironment(simulator)
        // The iPad Simulator has a Metal device, and MPSSupportsMTLDevice says yes to it, but MPSGraphDevice(mtlDevice:) raises an
        // Objective-C exception there, which ends the process. The CPU path runs instead.
        return nil
        #else
        guard let device = MTLCreateSystemDefaultDevice(), let queue = device.makeCommandQueue() else { return nil }
        self.device = device
        self.queue = queue
        graphDevice = MPSGraphDevice(mtlDevice: device)
        #endif
    }

    static func require() throws -> MetalEngine {
        guard let e = shared else {
            throw SimulatoError.metalUnavailable("no Metal device that this kit can use (none at all, or the iPad Simulator's)")
        }
        return e
    }

    /// The executable for `key`, built by `make` the first time.
    func step(_ key: String, limit requested: Int = ExecutionOptions.standard.metalExecutableCacheLimit,
              _ make: () -> MetalStep) -> MetalStep {
        let limit = max(1, requested)
        let hit: MetalStep? = cache.withLock { c in
            guard let i = c.firstIndex(where: { $0.key == key }) else { return nil }
            let entry = c.remove(at: i)
            c.append(entry)
            // The limit holds on a hit too (seven once stayed cached under limit 1).
            if c.count > limit { c.removeFirst(c.count - limit) }
            return entry.step
        }
        if let s = hit { return s }
        let s = make()
        cache.withLock { c in
            c.removeAll { $0.key == key }
            c.append((key, s))
            if c.count > limit { c.removeFirst(c.count - limit) }
        }
        return s
    }

    /// The number of compiled executables held.
    var cachedExecutables: Int { cache.withLock { $0.count } }

    /// A shared-storage tensor of `count` 32-bit or 64-bit elements, zeroed.
    func tensor(_ shape: [Int], _ type: MPSDataType) throws -> (MPSGraphTensorData, any MTLBuffer) {
        guard let bytes = MetalLimits.tensorBytes(shape, elementBytes: type == .complexFloat32 ? 8 : 4),
              bytes <= device.maxBufferLength else {
            throw SimulatoError.metalUnavailable("a tensor of shape \(shape) is larger than the device's largest buffer (\(device.maxBufferLength) bytes); use .cpu or a smaller batch")
        }
        guard let buffer = device.makeBuffer(length: max(bytes, 4), options: .storageModeShared) else {
            throw SimulatoError.metalFailure("the device made no buffer of \(bytes) bytes")
        }
        memset(buffer.contents(), 0, max(bytes, 4))
        return (MPSGraphTensorData(buffer, shape: shape.map { NSNumber(value: $0) }, dataType: type), buffer)
    }

    func floats(_ values: [Float], _ shape: [Int], _ type: MPSDataType = .float32) throws -> MPSGraphTensorData {
        let (t, b) = try tensor(shape, type)
        values.withUnsafeBytes { b.contents().copyMemory(from: $0.baseAddress!, byteCount: $0.count) }
        return t
    }

    func ints(_ values: [Int32], _ shape: [Int]) throws -> MPSGraphTensorData {
        let (t, b) = try tensor(shape, .int32)
        values.withUnsafeBytes { b.contents().copyMemory(from: $0.baseAddress!, byteCount: $0.count) }
        return t
    }

    /// A complex field as complex64 (interleaved), cast from float64.
    func complex(_ f: ComplexField, shape: [Int]? = nil) throws -> MPSGraphTensorData {
        var v = [Float](repeating: 0, count: 2 * f.real.count)
        for i in f.real.indices {
            v[2 * i] = Float(f.real[i])
            v[2 * i + 1] = Float(f.imaginary[i])
        }
        return try floats(v, shape ?? [f.nx, f.ny], .complexFloat32)
    }

    func check(_ cb: MPSCommandBuffer, _ what: String) throws {
        if cb.status == .error {
            throw SimulatoError.metalFailure("\(what): \(cb.error.map { "\($0)" } ?? "the command buffer failed")")
        }
    }
}

/// One compiled graph with its named placeholders.
struct MetalStep: @unchecked Sendable {
    let executable: MetalExecutable
    let placeholders: [String: MPSGraphTensor]

    func inputs(_ named: [String: MPSGraphTensorData]) -> [MPSGraphTensorData] {
        var map: [MPSGraphTensor: MPSGraphTensorData] = [:]
        for (name, data) in named { map[placeholders[name]!] = data }
        return executable.inputs(map)
    }
}

/// The graph pieces.
enum MetalGraphs {
    static func shape(_ a: [Int]) -> [NSNumber] { a.map { NSNumber(value: $0) } }

    /// The forward FFT, unscaled (NumPy's `fft2`).
    static var forward: MPSGraphFFTDescriptor {
        let d = MPSGraphFFTDescriptor()
        d.inverse = false
        d.scalingMode = .none
        return d
    }

    /// The inverse FFT scaled by 1/N (NumPy's `ifft2`).
    static var inverse: MPSGraphFFTDescriptor {
        let d = MPSGraphFFTDescriptor()
        d.inverse = true
        d.scalingMode = .size
        return d
    }

    static func energy(_ g: MPSGraph, _ x: MPSGraphTensor, axes: [NSNumber]) -> MPSGraphTensor {
        let re = g.realPartOfTensor(tensor: x, name: nil), im = g.imaginaryPartOfTensor(tensor: x, name: nil)
        return g.reductionSum(with: g.addition(g.multiplication(re, re, name: nil), g.multiplication(im, im, name: nil),
                                               name: nil), axes: axes, name: nil)
    }

    /// y · √((E_Y / E_X) (E_x / E_y)): the round trip's Σ|·|² made to follow Parseval as the device measured it before
    /// and after the forward transform (1 where E_X or E_y is 0). Ratios, not products: E_Y E_x overflowed float32 for a
    /// wave of amplitude 1e8.
    static func renormalized(_ g: MPSGraph, _ y: MPSGraphTensor, ex: MPSGraphTensor, eX: MPSGraphTensor, eY: MPSGraphTensor,
                             axes: [NSNumber]) -> MPSGraphTensor {
        let ey = energy(g, y, axes: axes)
        let zero = g.constant(0, dataType: .float32), one = g.constant(1, dataType: .float32)
        let ratio = g.multiplication(g.division(eY, eX, name: nil), g.division(ex, ey, name: nil), name: nil)
        let valid = g.logicalAND(g.greaterThan(eX, zero, name: nil), g.greaterThan(ey, zero, name: nil), name: nil)
        let s = g.select(predicate: valid, trueTensor: g.squareRoot(with: ratio, name: nil), falseTensor: one, name: nil)
        return g.multiplication(y, g.cast(s, to: .complexFloat32, name: "s"), name: nil)
    }

    /// V [nx, ny] from the merged deltas of E elements: Re IFFT(Σ_e FFT(δ_e) · K_e).
    static func potential(_ g: MPSGraph, idx: MPSGraphTensor, w: MPSGraphTensor, kernels: MPSGraphTensor,
                          elements: Int, nx: Int, ny: Int) -> MPSGraphTensor {
        let d = g.scatter(w, indices: idx, shape: shape([elements * nx * ny]), axis: 0, mode: .add, name: nil)
        let d3 = g.cast(g.reshape(d, shape: shape([elements, nx, ny]), name: nil), to: .complexFloat32, name: "d")
        let f = g.fastFourierTransform(d3, axes: [1, 2], descriptor: forward, name: nil)
        let fk = g.multiplication(f, g.cast(kernels, to: .complexFloat32, name: "k"), name: nil)
        let sum = g.reductionSum(with: fk, axis: 0, name: nil)
        let v = g.realPartOfTensor(tensor: g.fastFourierTransform(sum, axes: [1, 2], descriptor: inverse, name: nil),
                                   name: nil)
        return g.reshape(v, shape: shape([nx, ny]), name: nil)
    }

    /// t = IFFT(FFT(exp(iσV)) · A), [nx, ny].
    static func transmission(_ g: MPSGraph, v: MPSGraphTensor, sigma: MPSGraphTensor, aperture: MPSGraphTensor,
                             renormalize: Bool) -> MPSGraphTensor {
        let phase = g.multiplication(v, sigma, name: nil)
        let e = g.complexTensor(realTensor: g.cos(with: phase, name: nil), imaginaryTensor: g.sin(with: phase, name: nil),
                                name: nil)
        let spectrum = g.fastFourierTransform(e, axes: [0, 1], descriptor: forward, name: nil)
        let limited = g.multiplication(spectrum, g.cast(aperture, to: .complexFloat32, name: "a"), name: nil)
        let t = g.fastFourierTransform(limited, axes: [0, 1], descriptor: inverse, name: nil)
        guard renormalize else { return t }
        let axes: [NSNumber] = [0, 1]
        return renormalized(g, t, ex: energy(g, e, axes: axes), eX: energy(g, spectrum, axes: axes),
                            eY: energy(g, limited, axes: axes), axes: axes)
    }

    /// ψ ← IFFT(FFT(ψ · t) · P) over a batch [B, nx, ny].
    static func propagate(_ g: MPSGraph, psi: MPSGraphTensor, t: MPSGraphTensor, p: MPSGraphTensor,
                          renormalize: Bool) -> MPSGraphTensor {
        let x = g.multiplication(psi, t, name: nil)
        let spectrum = g.fastFourierTransform(x, axes: [1, 2], descriptor: forward, name: nil)
        let propagated = g.multiplication(spectrum, p, name: nil)
        let y = g.fastFourierTransform(propagated, axes: [1, 2], descriptor: inverse, name: nil)
        guard renormalize else { return y }
        let axes: [NSNumber] = [1, 2]
        return renormalized(g, y, ex: energy(g, x, axes: axes), eX: energy(g, spectrum, axes: axes),
                            eY: energy(g, propagated, axes: axes), axes: axes)
    }
}

/// A potential prepared on the device for one beam: per-slice data, the kernels, the aperture, the propagators.
/// Repeated slices share one tensor.
struct MetalPreparedPotential: @unchecked Sendable {
    let grid: Grid
    let source: MetalSliceSource
    /// `.atoms`: (indices, weights) per slice; `.values`: V per slice in `values`; `.transmissions`: t per slice.
    let indices: [MPSGraphTensorData]
    let weights: [MPSGraphTensorData]
    let values: [MPSGraphTensorData]
    var transmissions: [MPSGraphTensorData] = []
    /// `.transmissions`: whether they were made with the per-step renormalisation; a run must use the same setting.
    var renormalizedTransmissions = false
    let kernels: MPSGraphTensorData?
    let aperture: MPSGraphTensorData
    let propagators: [MPSGraphTensorData]
    let sigma: MPSGraphTensorData
    var sliceCount: Int { propagators.count }
}

extension MetalMultislice {
    /// The contributions of slice j as unique (flat index e · N + ix · ny + iy, weight) pairs: the bilinear weights of
    /// `SliceBuilder.superposeDeltas`, summed per pixel in float64 on the host.
    static func contributions(_ potential: Potential, elements: [Int]) -> [[(Int, Double)]] {
        let grid = potential.grid
        let n = grid.count, nx = grid.nx, ny = grid.ny
        let element = Dictionary(uniqueKeysWithValues: elements.enumerated().map { ($0.element, $0.offset) })
        var perSlice = [[Int: Double]](repeating: [:], count: potential.sliceCount)
        func mod(_ a: Int, _ m: Int) -> Int { let r = a % m; return r < 0 ? r + m : r }
        for (a, atom) in potential.atoms.enumerated() {
            let j = potential.sliceOfAtom[a]
            let e = element[atom.atomicNumber]!
            let px = atom.position.x / grid.samplingX, py = atom.position.y / grid.samplingY
            let r = Int(px.rounded(.down)), c = Int(py.rounded(.down))
            let x = px - Double(r), y = py - Double(c)
            let xy = x * y
            let w = [1 + xy - y - x, x - xy, y - xy, xy]
            for k in 0..<4 {
                let i = mod(r + (k == 1 || k == 3 ? 1 : 0), nx)
                let jj = mod(c + (k >= 2 ? 1 : 0), ny)
                perSlice[j][e * n + i * ny + jj, default: 0] += w[k]
            }
        }
        return perSlice.map { $0.sorted { $0.key < $1.key }.map { ($0.key, $0.value) } }
    }

    /// `potential` on the device: each distinct slice's contributions uploaded once, and its transmission made once
    /// when slices repeat and the distinct ones fit `options.metalTransmissionCacheBytes` (#122).
    static func prepare(_ potential: Potential, beam: ElectronBeam, tilt: SIMD2<Double> = .zero,
                        options: ExecutionOptions = .standard, engine: MetalEngine) throws -> MetalPreparedPotential {
        WorkCounter.current?.countPreparation()
        let grid = potential.grid
        let elements = Set(potential.atoms.map(\.atomicNumber)).sorted()
        let e = max(elements.count, 1)
        // The scatter indices are 32-bit: elements × grid points must fit an Int32.
        guard MetalLimits.scatterIndexFits(elements: e, points: grid.count) else {
            throw SimulatoError.metalUnavailable("\(e) elements on \(grid.count) grid points exceed the GPU potential's 32-bit index; use .cpu")
        }
        let lists = contributions(potential, elements: elements)
        // Padded to a power of two (at least 16) so potentials of similar size share one executable; padding adds 0 at 0.
        var m = 16
        while m < (lists.map(\.count).max() ?? 0) { m *= 2 }
        let first = potential.firstEqualSlices()
        var indices: [MPSGraphTensorData] = [], weights: [MPSGraphTensorData] = []
        for (j, list) in lists.enumerated() {
            guard first[j] == j else {
                indices.append(indices[first[j]])
                weights.append(weights[first[j]])
                continue
            }
            var idx = [Int32](repeating: 0, count: m), w = [Float](repeating: 0, count: m)
            for (k, (i, v)) in list.enumerated() {
                idx[k] = Int32(i)
                w[k] = Float(v)
            }
            indices.append(try engine.ints(idx, [m]))
            weights.append(try engine.floats(w, [m]))
        }
        let builder = try SliceBuilder(grid: grid, parameterization: potential.parameterization)
        var k = [Float](repeating: 0, count: e * grid.count)
        for (q, z) in elements.enumerated() {
            let kernel = try builder.kernel(z)
            for i in 0..<grid.count { k[q * grid.count + i] = Float(kernel[i]) }
        }
        let prepared = MetalPreparedPotential(
            grid: grid, source: .atoms(elements: e, contributions: m), indices: indices, weights: weights, values: [],
            kernels: try engine.floats(k, [e, grid.nx, grid.ny]),
            aperture: try engine.floats(Antialias.aperture(on: grid).map(Float.init), [grid.nx, grid.ny]),
            propagators: try propagators(potential.sliceThicknesses, grid: grid, beam: beam, tilt: tilt, engine: engine),
            sigma: try engine.floats([Float(beam.interactionParameter)], [1]))
        return try cachingTransmissions(prepared, firstEqual: first, options: options, engine: engine)
    }

    /// The same for built slices: each slice `Potential.build()` found distinct uploaded once, its transmission cached
    /// as above (slices from elsewhere are all taken as distinct; nothing is compared).
    static func prepare(_ potential: ProjectedPotential, beam: ElectronBeam, tilt: SIMD2<Double> = .zero,
                        options: ExecutionOptions = .standard, engine: MetalEngine) throws -> MetalPreparedPotential {
        WorkCounter.current?.countPreparation()
        let grid = potential.grid
        let first = potential.firstEqualSlices
        var values: [MPSGraphTensorData] = []
        for (j, slice) in potential.slices.enumerated() {
            if first[j] == j {
                values.append(try engine.floats(slice.values.map(Float.init), [grid.nx, grid.ny]))
            } else {
                values.append(values[first[j]])
            }
        }
        let prepared = MetalPreparedPotential(
            grid: grid, source: .values, indices: [], weights: [], values: values, kernels: nil,
            aperture: try engine.floats(Antialias.aperture(on: grid).map(Float.init), [grid.nx, grid.ny]),
            propagators: try propagators(potential.slices.map(\.thickness), grid: grid, beam: beam, tilt: tilt, engine: engine),
            sigma: try engine.floats([Float(beam.interactionParameter)], [1]))
        return try cachingTransmissions(prepared, firstEqual: first, options: options, engine: engine)
    }

    /// Whether `distinct` slices' transmissions (8 bytes per grid point each) are cached for a run of `slices` slices
    /// on `points` grid points: only when some slice repeats and they fit `cacheBytes` (#122).
    static func cachesTransmissions(distinct: Int, slices: Int, points: Int, cacheBytes: Int) -> Bool {
        let (perSlice, o1) = points.multipliedReportingOverflow(by: 8)
        let (bytes, o2) = perSlice.multipliedReportingOverflow(by: distinct)
        return distinct < slices && !o1 && !o2 && bytes <= cacheBytes
    }

    /// `p` with the transmission of each distinct slice made once on the device (the graph each step would run, with
    /// `options.metalRenormalization`) and shared by its repeats; `p` itself when no slice repeats or they do not fit.
    /// One command buffer per distinct slice, so the device holds one slice's intermediates at a time.
    static func cachingTransmissions(_ p: MetalPreparedPotential, firstEqual first: [Int], options: ExecutionOptions,
                                     engine: MetalEngine) throws -> MetalPreparedPotential {
        let distinct = first.indices.filter { first[$0] == $0 }
        guard cachesTransmissions(distinct: distinct.count, slices: first.count, points: p.grid.count,
                                  cacheBytes: options.metalTransmissionCacheBytes) else { return p }
        let nx = p.grid.nx, ny = p.grid.ny
        let exe = engine.locked { transmissionExecutable(p, renormalize: options.metalRenormalization, engine: engine) }
        var made: [Int: MPSGraphTensorData] = [:]
        for j in distinct {
            try Task.checkCancellation()
            WorkCounter.current?.countTransmission()
            let (t, _) = try engine.tensor([nx, ny], .complexFloat32)
            try engine.locked {
                try autoreleasepool {
                    let cb = MPSCommandBuffer(from: engine.queue)
                    var named = ["aperture": p.aperture, "sigma": p.sigma]
                    switch p.source {
                    case .atoms:
                        named["idx"] = p.indices[j]
                        named["w"] = p.weights[j]
                        named["kernels"] = p.kernels!
                    case .values:
                        named["v"] = p.values[j]
                    case .transmissions:
                        break
                    }
                    _ = exe.executable.executable.encode(to: cb, inputs: exe.inputs(named), results: [t],
                                                         executionDescriptor: nil)
                    engine.notePeak()
                    cb.commit()
                    cb.waitUntilCompleted()
                    try engine.check(cb, "transmission of slice \(j)")
                }
            }
            made[j] = t
        }
        return MetalPreparedPotential(grid: p.grid, source: .transmissions, indices: [], weights: [], values: [],
                                      transmissions: first.map { made[$0]! },
                                      renormalizedTransmissions: options.metalRenormalization, kernels: nil, aperture: p.aperture,
                                      propagators: p.propagators, sigma: p.sigma)
    }

    /// The transmission of one slice from its atoms or its V: the steps' own graph pieces, without the wave.
    static func transmissionExecutable(_ p: MetalPreparedPotential, renormalize: Bool, engine: MetalEngine) -> MetalStep {
        let nx = p.grid.nx, ny = p.grid.ny
        return engine.step("transmission \(p.source) \(nx)x\(ny) r\(renormalize)") {
            let g = MPSGraph()
            let aperture = g.placeholder(shape: MetalGraphs.shape([nx, ny]), dataType: .float32, name: "aperture")
            let sigma = g.placeholder(shape: [1], dataType: .float32, name: "sigma")
            var feeds: [(MPSGraphTensor, [Int], MPSDataType)] = [(aperture, [nx, ny], .float32), (sigma, [1], .float32)]
            var named = ["aperture": aperture, "sigma": sigma]
            let v = sliceValues(g, p.source, nx: nx, ny: ny, feeds: &feeds, named: &named)
            let t = MetalGraphs.transmission(g, v: v, sigma: sigma, aperture: aperture, renormalize: renormalize)
            return MetalStep(executable: MetalExecutable(g, device: engine.graphDevice, feeds: feeds, targets: [t]),
                             placeholders: named)
        }
    }

    /// V of one slice in graph `g`: built from the atoms' placeholders, or the uploaded values' placeholder.
    static func sliceValues(_ g: MPSGraph, _ source: MetalSliceSource, nx: Int, ny: Int,
                            feeds: inout [(MPSGraphTensor, [Int], MPSDataType)],
                            named: inout [String: MPSGraphTensor]) -> MPSGraphTensor {
        switch source {
        case .atoms(let e, let m):
            let idx = g.placeholder(shape: [NSNumber(value: m)], dataType: .int32, name: "idx")
            let w = g.placeholder(shape: [NSNumber(value: m)], dataType: .float32, name: "w")
            let k = g.placeholder(shape: MetalGraphs.shape([e, nx, ny]), dataType: .float32, name: "kernels")
            feeds += [(idx, [m], .int32), (w, [m], .float32), (k, [e, nx, ny], .float32)]
            named["idx"] = idx
            named["w"] = w
            named["kernels"] = k
            return MetalGraphs.potential(g, idx: idx, w: w, kernels: k, elements: e, nx: nx, ny: ny)
        case .values, .transmissions:
            let values = g.placeholder(shape: MetalGraphs.shape([nx, ny]), dataType: .float32, name: "v")
            feeds.append((values, [nx, ny], .float32))
            named["v"] = values
            return values
        }
    }

    /// One complex64 propagator per distinct thickness, computed by the CPU path's code in float64.
    static func propagators(_ thicknesses: [Double], grid: Grid, beam: ElectronBeam, tilt: SIMD2<Double> = .zero,
                            engine: MetalEngine) throws -> [MPSGraphTensorData] {
        var byThickness: [Double: MPSGraphTensorData] = [:]
        return try thicknesses.map { dz in
            if let p = byThickness[dz] { return p }
            let p = try engine.complex(Multislice.propagator(grid: grid, beam: beam, thickness: dz, tilt: tilt))
            byThickness[dz] = p
            return p
        }
    }

    /// The step executable for a prepared potential and a batch of b waves.
    static func stepExecutable(_ p: MetalPreparedPotential, batch b: Int, options: ExecutionOptions,
                               engine: MetalEngine) -> MetalStep {
        let nx = p.grid.nx, ny = p.grid.ny
        return engine.step("step \(p.source) \(nx)x\(ny) b\(b) r\(options.metalRenormalization)",
                           limit: options.metalExecutableCacheLimit) {
            let g = MPSGraph()
            let psi = g.placeholder(shape: MetalGraphs.shape([b, nx, ny]), dataType: .complexFloat32, name: "psi")
            let prop = g.placeholder(shape: MetalGraphs.shape([nx, ny]), dataType: .complexFloat32, name: "p")
            var feeds: [(MPSGraphTensor, [Int], MPSDataType)] = [
                (psi, [b, nx, ny], .complexFloat32), (prop, [nx, ny], .complexFloat32),
            ]
            var named = ["psi": psi, "p": prop]
            let t: MPSGraphTensor
            if p.source == .transmissions {
                t = g.placeholder(shape: MetalGraphs.shape([nx, ny]), dataType: .complexFloat32, name: "t")
                feeds.append((t, [nx, ny], .complexFloat32))
                named["t"] = t
            } else {
                let aperture = g.placeholder(shape: MetalGraphs.shape([nx, ny]), dataType: .float32, name: "aperture")
                let sigma = g.placeholder(shape: [1], dataType: .float32, name: "sigma")
                feeds += [(aperture, [nx, ny], .float32), (sigma, [1], .float32)]
                named["aperture"] = aperture
                named["sigma"] = sigma
                let v = sliceValues(g, p.source, nx: nx, ny: ny, feeds: &feeds, named: &named)
                t = MetalGraphs.transmission(g, v: v, sigma: sigma, aperture: aperture,
                                             renormalize: options.metalRenormalization)
            }
            let out = MetalGraphs.propagate(g, psi: psi, t: t, p: prop, renormalize: options.metalRenormalization)
            return MetalStep(executable: MetalExecutable(g, device: engine.graphDevice, feeds: feeds, targets: [out]),
                             placeholders: named)
        }
    }

    static func stepInputs(_ p: MetalPreparedPotential, slice j: Int, psi: MPSGraphTensorData) -> [String: MPSGraphTensorData] {
        var named = ["psi": psi, "p": p.propagators[j]]
        switch p.source {
        case .atoms:
            named["aperture"] = p.aperture
            named["sigma"] = p.sigma
            named["idx"] = p.indices[j]
            named["w"] = p.weights[j]
            named["kernels"] = p.kernels!
        case .values:
            named["aperture"] = p.aperture
            named["sigma"] = p.sigma
            named["v"] = p.values[j]
        case .transmissions:
            named["t"] = p.transmissions[j]
        }
        return named
    }

    /// The slices one chunk starts with; then doubled while a chunk takes under `chunkTimes.lowerBound` and halved while
    /// it takes over `chunkTimes.upperBound`, between 1 and `maximumChunk`.
    static let firstChunk = 8
    static let maximumChunk = 1024
    static let chunkTimes = Duration.milliseconds(50)...Duration.milliseconds(150)

    /// Propagates the batch in `psi` (shape [b, nx, ny], overwritten) through every slice in chunks: each chunk is one
    /// command buffer, committed at its end, at each plane in `planes` (zero-based slice indices; the last slice always)
    /// where `read` gets the wave, and after about 50 to 150 ms of work. The run lock is held for a chunk only. Before
    /// each chunk the task's cancellation is checked (`CancellationError`); after each, `afterChunk` gets the slices done,
    /// with no lock held. Every slice and every batch runs in its own autorelease pool: without one, each batch's buffers
    /// lived to the end of the scan (the first benchmark: 73 GB at 1024², 4096 positions). `scratch`, the second wave
    /// buffer, is allocated when nil; `afterLast(command buffer, exit)` encodes more work into the last chunk before its
    /// commit, so that it costs no wait of its own (#61).
    static func propagate(_ p: MetalPreparedPotential, psi: MPSGraphTensorData, batch b: Int, planes: Set<Int>,
                          options: ExecutionOptions, engine: MetalEngine, scratch: MPSGraphTensorData? = nil,
                          afterChunk: (Int) throws -> Void = { _ in },
                          afterLast: ((MPSCommandBuffer, MPSGraphTensorData) throws -> Void)? = nil,
                          read: (Int, MPSGraphTensorData) throws -> Void) throws {
        // No slice: the wave passes unchanged (the CPU path's answer; `0...last` trapped).
        guard p.sliceCount > 0 else {
            if let afterLast {
                try engine.locked {
                    let cb = MPSCommandBuffer(from: engine.queue)
                    try afterLast(cb, psi)
                    cb.commit()
                    WorkCounter.current?.countDeviceWait()
                    cb.waitUntilCompleted()
                    try engine.check(cb, "the work after the last slice")
                }
            }
            return try read(-1, psi)
        }
        precondition(p.source != .transmissions || p.renormalizedTransmissions == options.metalRenormalization,
                     "a potential prepared with metalRenormalization \(p.renormalizedTransmissions) runs with the same setting")
        let step = engine.locked { stepExecutable(p, batch: b, options: options, engine: engine) }
        var current = psi
        var other = try scratch ?? engine.tensor([b, p.grid.nx, p.grid.ny], .complexFloat32).0
        let last = p.sliceCount - 1
        var chunk = firstChunk
        var next = 0
        while next <= last {
            try Task.checkCancellation()
            var took = Duration.zero
            let first = next
            try engine.locked {
                let started = ContinuousClock.now
                let cb = MPSCommandBuffer(from: engine.queue)
                var j = first
                while true {
                    autoreleasepool {
                        _ = step.executable.executable.encode(to: cb, inputs: step.inputs(stepInputs(p, slice: j, psi: current)),
                                                              results: [other], executionDescriptor: nil)
                    }
                    swap(&current, &other)
                    if planes.contains(j) || j == last || j - first + 1 >= chunk { break }
                    j += 1
                }
                try autoreleasepool {
                    if j == last, let afterLast { try afterLast(cb, current) }
                    engine.notePeak()
                    cb.commit()
                    WorkCounter.current?.countDeviceWait()
                    cb.waitUntilCompleted()
                    took = ContinuousClock.now - started
                    try engine.check(cb, "slice \(j)")
                    if planes.contains(j) || j == last { try read(j, current) }
                }
                next = j + 1
            }
            if took < chunkTimes.lowerBound {
                chunk = min(maximumChunk, chunk * 2)
            } else if took > chunkTimes.upperBound {
                chunk = max(1, chunk / 2)
            }
            try afterChunk(next)
        }
    }

    /// Complex64 [b, nx, ny] as float64 fields, the first `count` of them (all when nil).
    static func fields(_ data: MPSGraphTensorData, batch b: Int, grid: Grid, count: Int? = nil) -> [ComplexField] {
        var interleaved = [Float](repeating: 0, count: 2 * grid.count * b)
        data.mpsndarray().readBytes(&interleaved, strideBytes: nil)
        return (0..<(count ?? b)).map { k in
            var f = ComplexField(nx: grid.nx, ny: grid.ny)
            let base = 2 * grid.count * k
            for i in 0..<grid.count {
                f.real[i] = Double(interleaved[base + 2 * i])
                f.imaginary[i] = Double(interleaved[base + 2 * i + 1])
            }
            return f
        }
    }

    /// The batch size whose waves fit in 512 MB.
    static func batchSize(_ grid: Grid, bytes: Int = ExecutionOptions.standard.metalBatchBytes) -> Int {
        max(1, bytes / (grid.count * 8 * 3))
    }

    /// The batches of a run of `count` waves: the first index, the waves used and the batch compiled, by
    /// `options.metalBatchBytes` and `options.metalBatchShapes`.
    static func batchPlan(count: Int, grid: Grid, options: ExecutionOptions) -> [(start: Int, used: Int, compiled: Int)] {
        let size = batchSize(grid, bytes: options.metalBatchBytes)
        return stride(from: 0, to: count, by: size).map { start in
            let used = min(size, count - start)
            return (start, used, compiledBatch(used, size: size, shapes: options.metalBatchShapes))
        }
    }

    /// The batch an executable is compiled for: b rounded up to a power of two, at most `size` (so a run compiles a few
    /// batch shapes, not one per remainder); the extra waves are zeros and are not read.
    static func compiledBatch(_ b: Int, size: Int, shapes: MetalBatchShapes = .powersOfTwo) -> Int {
        guard shapes == .powersOfTwo else { return b }
        var e = 1
        while e < b { e *= 2 }
        return min(e, max(size, b))
    }

    /// The waves of one incident at the requested planes (−1: the incident itself, which the caller adds);
    /// `afterChunk` gets the slices done after each chunk.
    static func run(_ incident: Waves, prepared p: MetalPreparedPotential, planes: [Int],
                    options: ExecutionOptions = .standard, afterChunk: (Int) throws -> Void = { _ in }) throws -> [Waves] {
        let engine = try MetalEngine.require()
        var result: [Waves] = []
        if planes.first == -1 { result.append(incident) }
        let wanted = Set(planes.filter { $0 >= 0 })
        let psi = try engine.complex(incident.field, shape: [1, p.grid.nx, p.grid.ny])
        try propagate(p, psi: psi, batch: 1, planes: wanted, options: options, engine: engine,
                      afterChunk: afterChunk) { j, data in
            guard wanted.contains(j) else { return }
            result.append(Waves.unchecked(field: fields(data, batch: 1, grid: p.grid)[0], grid: p.grid, beam: incident.beam,
                                normalization: incident.normalization, tilt: incident.tilt))
        }
        return result
    }

    /// The exit waves of a batch of incidents (after the last slice), in input order, in batches that fit 512 MB;
    /// `afterChunk(waves done, slices of the current batch done, waves in the current batch)` after each chunk.
    static func runBatch(_ incidents: [ComplexField], prepared p: MetalPreparedPotential,
                         options: ExecutionOptions = .standard,
                         afterChunk: (Int, Int, Int) throws -> Void = { _, _, _ in }) throws -> [ComplexField] {
        let engine = try MetalEngine.require()
        var out: [ComplexField] = []
        for (start, used, b) in batchPlan(count: incidents.count, grid: p.grid, options: options) {
            try autoreleasepool {
                let chunk = Array(incidents[start..<(start + used)])
                var v = [Float](repeating: 0, count: 2 * p.grid.count * b)
                for (k, f) in chunk.enumerated() {
                    let base = 2 * p.grid.count * k
                    for i in 0..<p.grid.count {
                        v[base + 2 * i] = Float(f.real[i])
                        v[base + 2 * i + 1] = Float(f.imaginary[i])
                    }
                }
                let psi = try engine.floats(v, [b, p.grid.nx, p.grid.ny], .complexFloat32)
                try propagate(p, psi: psi, batch: b, planes: [], options: options, engine: engine,
                              afterChunk: { try afterChunk(start, $0, used) }) { j, data in
                    if j == p.sliceCount - 1 { out += fields(data, batch: b, grid: p.grid, count: chunk.count) }
                }
            }
        }
        return out
    }

    /// Slice by slice, V of a `Potential` as the GPU builds it, widened to float64 (for the tests).
    package static func gpuPotentialSlices(_ potential: Potential) throws -> [[Double]] {
        let engine = try MetalEngine.require()
        engine.runLock.lock()
        defer { engine.runLock.unlock() }
        let beam = try ElectronBeam(energy: 100e3)
        let p = try prepare(potential, beam: beam, options: ExecutionOptions(metalTransmissionCacheBytes: 0), engine: engine)
        guard case .atoms(let e, let m) = p.source else { return [] }
        let nx = p.grid.nx, ny = p.grid.ny
        let step = engine.step("potential e\(e) m\(m) \(nx)x\(ny)") {
            let g = MPSGraph()
            let idx = g.placeholder(shape: [NSNumber(value: m)], dataType: .int32, name: "idx")
            let w = g.placeholder(shape: [NSNumber(value: m)], dataType: .float32, name: "w")
            let k = g.placeholder(shape: MetalGraphs.shape([e, nx, ny]), dataType: .float32, name: "kernels")
            let v = MetalGraphs.potential(g, idx: idx, w: w, kernels: k, elements: e, nx: nx, ny: ny)
            return MetalStep(executable: MetalExecutable(g, device: engine.graphDevice,
                                                         feeds: [(idx, [m], .int32), (w, [m], .float32),
                                                                 (k, [e, nx, ny], .float32)], targets: [v]),
                             placeholders: ["idx": idx, "w": w, "kernels": k])
        }
        return try (0..<p.sliceCount).map { j in
            let cb = MPSCommandBuffer(from: engine.queue)
            let out = step.executable.executable.encode(
                to: cb, inputs: step.inputs(["idx": p.indices[j], "w": p.weights[j], "kernels": p.kernels!]),
                results: nil, executionDescriptor: nil)
            cb.commit()
            cb.waitUntilCompleted()
            try engine.check(cb, "potential slice \(j)")
            var v = [Float](repeating: 0, count: p.grid.count)
            out[0].mpsndarray().readBytes(&v, strideBytes: nil)
            return v.map(Double.init)
        }
    }
}

extension MetalMultislice {
    /// IFFT(Ψ₀ · r_x ⊗ r_y) for a batch of b positions.
    static func probeStep(nx: Int, ny: Int, batch b: Int,
                          limit: Int = ExecutionOptions.standard.metalExecutableCacheLimit,
                          engine: MetalEngine) -> MetalStep {
        return engine.step("probes \(nx)x\(ny) b\(b)", limit: limit) {
            let g = MPSGraph()
            let s = g.placeholder(shape: MetalGraphs.shape([nx, ny]), dataType: .complexFloat32, name: "spectrum")
            let rx = g.placeholder(shape: MetalGraphs.shape([b, nx, 1]), dataType: .complexFloat32, name: "rx")
            let ry = g.placeholder(shape: MetalGraphs.shape([b, 1, ny]), dataType: .complexFloat32, name: "ry")
            let shifted = g.multiplication(g.multiplication(s, rx, name: nil), ry, name: nil)
            let psi = g.fastFourierTransform(shifted, axes: [1, 2], descriptor: MetalGraphs.inverse, name: nil)
            return MetalStep(executable: MetalExecutable(g, device: engine.graphDevice, feeds: [
                (s, [nx, ny], .complexFloat32), (rx, [b, nx, 1], .complexFloat32), (ry, [b, 1, ny], .complexFloat32),
            ], targets: [psi]), placeholders: ["spectrum": s, "rx": rx, "ry": ry])
        }
    }

    /// The probes at the given ramps as the GPU builds them, widened to float64.
    package static func gpuProbes(spectrum: ComplexField, ramps: [(x: ComplexField, y: ComplexField)],
                                  grid: Grid) throws -> [ComplexField] {
        let engine = try MetalEngine.require()
        engine.runLock.lock()
        defer { engine.runLock.unlock() }
        let b = ramps.count, nx = grid.nx, ny = grid.ny
        var rx = [Float](repeating: 0, count: 2 * b * nx), ry = [Float](repeating: 0, count: 2 * b * ny)
        for (k, r) in ramps.enumerated() {
            for i in 0..<nx { rx[2 * (k * nx + i)] = Float(r.x.real[i]); rx[2 * (k * nx + i) + 1] = Float(r.x.imaginary[i]) }
            for i in 0..<ny { ry[2 * (k * ny + i)] = Float(r.y.real[i]); ry[2 * (k * ny + i) + 1] = Float(r.y.imaginary[i]) }
        }
        let step = probeStep(nx: nx, ny: ny, batch: b, engine: engine)
        let (psi, _) = try engine.tensor([b, nx, ny], .complexFloat32)
        let cb = MPSCommandBuffer(from: engine.queue)
        _ = step.executable.executable.encode(
            to: cb, inputs: step.inputs(["spectrum": try engine.complex(spectrum),
                                         "rx": try engine.floats(rx, [b, nx, 1], .complexFloat32),
                                         "ry": try engine.floats(ry, [b, 1, ny], .complexFloat32)]),
            results: [psi], executionDescriptor: nil)
        cb.commit()
        cb.waitUntilCompleted()
        try engine.check(cb, "probes")
        return fields(psi, batch: b, grid: grid)
    }

    /// Scans: for each position the probe IFFT(Ψ₀ · r_x ⊗ r_y) built on the GPU,
    /// propagated, and its diffraction intensity |FFT(ψ)|² · scale read back widened to float64, `deliver(position, values)`.
    static func scanIntensities(spectrum: ComplexField, positions count: Int,
                                ramps: (Int) throws -> (x: ComplexField, y: ComplexField),
                                potential p: MetalPreparedPotential, intensityScale: Double,
                                options: ExecutionOptions = .standard,
                                afterChunk: (Int, Int, Int) throws -> Void = { _, _, _ in },
                                deliver: (Int, [Double]) throws -> Void) throws {
        let engine = try MetalEngine.require()
        let nx = p.grid.nx, ny = p.grid.ny, n = p.grid.count
        let spectrumData = try engine.complex(spectrum)
        let scale = try engine.floats([Float(intensityScale)], [1])
        // One set of buffers per batch shape, reused by every batch of it (#61: they were allocated per batch).
        var buffers: ScanBuffers?
        for (start, used, b) in batchPlan(count: count, grid: p.grid, options: options) {
            if buffers?.batch != b { buffers = try ScanBuffers(batch: b, nx: nx, ny: ny, engine: engine) }
            let buf = buffers!
            try autoreleasepool {
                let probes = engine.locked {
                    probeStep(nx: nx, ny: ny, batch: b, limit: options.metalExecutableCacheLimit, engine: engine)
                }
                let intensities = engine.locked {
                    engine.step("intensities \(nx)x\(ny) b\(b)", limit: options.metalExecutableCacheLimit) {
                        let g = MPSGraph()
                        let psi = g.placeholder(shape: MetalGraphs.shape([b, nx, ny]), dataType: .complexFloat32, name: "psi")
                        let sc = g.placeholder(shape: [1], dataType: .float32, name: "scale")
                        let f = g.fastFourierTransform(psi, axes: [1, 2], descriptor: MetalGraphs.forward, name: nil)
                        let re = g.realPartOfTensor(tensor: f, name: nil), im = g.imaginaryPartOfTensor(tensor: f, name: nil)
                        let i2 = g.addition(g.multiplication(re, re, name: nil), g.multiplication(im, im, name: nil), name: nil)
                        let out = g.multiplication(i2, sc, name: nil)
                        return MetalStep(executable: MetalExecutable(g, device: engine.graphDevice, feeds: [
                            (psi, [b, nx, ny], .complexFloat32), (sc, [1], .float32),
                        ], targets: [out]), placeholders: ["psi": psi, "scale": sc])
                    }
                }
                // The padded positions get zero ramps: zero probes, never read.
                let rx = buf.rxBuffer.contents().bindMemory(to: Float.self, capacity: 2 * b * nx)
                let ry = buf.ryBuffer.contents().bindMemory(to: Float.self, capacity: 2 * b * ny)
                (rx + 2 * used * nx).update(repeating: 0, count: 2 * (b - used) * nx)
                (ry + 2 * used * ny).update(repeating: 0, count: 2 * (b - used) * ny)
                for k in 0..<used {
                    let (fx, fy) = try ramps(start + k)
                    for i in 0..<nx {
                        rx[2 * (k * nx + i)] = Float(fx.real[i])
                        rx[2 * (k * nx + i) + 1] = Float(fx.imaginary[i])
                    }
                    for i in 0..<ny {
                        ry[2 * (k * ny + i)] = Float(fy.real[i])
                        ry[2 * (k * ny + i) + 1] = Float(fy.imaginary[i])
                    }
                }
                // The probes go to the queue without a wait: the queue runs the first chunk after them (#61). Their
                // command buffer is checked once the batch is done.
                let probeBuffer = engine.locked { () -> MPSCommandBuffer in
                    let cb = MPSCommandBuffer(from: engine.queue)
                    _ = probes.executable.executable.encode(
                        to: cb, inputs: probes.inputs(["spectrum": spectrumData, "rx": buf.rx, "ry": buf.ry]),
                        results: [buf.psi], executionDescriptor: nil)
                    cb.commit()
                    return cb
                }
                // The intensities ride in the last chunk's command buffer: one wait per chunk, none besides. A failure of
                // the probes is reported first, also when the propagation throws.
                do {
                    try propagate(p, psi: buf.psi, batch: b, planes: [], options: options, engine: engine,
                                  scratch: buf.other,
                                  afterChunk: { try afterChunk(start, $0, used) },
                                  afterLast: { cb, exit in
                                      _ = intensities.executable.executable.encode(
                                          to: cb, inputs: intensities.inputs(["psi": exit, "scale": scale]),
                                          results: [buf.values], executionDescriptor: nil)
                                  }) { j, _ in
                        guard j == p.sliceCount - 1 || j == -1 else { return }
                        try engine.check(probeBuffer, "probes")
                        let pointer = buf.valuesBuffer.contents().bindMemory(to: Float.self, capacity: b * n)
                        for k in 0..<used {
                            let values = [Double](unsafeUninitializedCapacity: n) { out, initialized in
                                vDSP_vspdp(pointer + k * n, 1, out.baseAddress!, 1, vDSP_Length(n))
                                initialized = n
                            }
                            try deliver(start + k, values)
                        }
                    }
                } catch {
                    try engine.check(probeBuffer, "probes")
                    throw error
                }
            }
        }
    }
}

extension Multislice {
    /// A scan on Metal, for the STEM driver: the probe Ψ₀ (`spectrum`, normalised,
    /// unshifted) shifted by `ramps(q)` and built on the GPU, propagated through `potential`, and the diffraction
    /// intensity |FFT(ψ)|² of each position delivered in position order, widened to float64. `afterChunk(first position
    /// of the batch, slices done, positions in the batch)` after each chunk of slices, with no lock held.
    package static func metalScanIntensities(spectrum: ComplexField, positions: Int,
                                             ramps: (Int) throws -> (x: ComplexField, y: ComplexField),
                                             through potential: ProjectedPotential, beam: ElectronBeam,
                                             tilt: SIMD2<Double> = .zero, options: ExecutionOptions = .standard,
                                             afterChunk: (Int, Int, Int) throws -> Void = { _, _, _ in },
                                             deliver: (Int, [Double]) throws -> Void) throws {
        let engine = try MetalEngine.require()
        let prepared = try MetalMultislice.prepare(potential, beam: beam, tilt: tilt, options: options, engine: engine)
        try MetalMultislice.scanIntensities(spectrum: spectrum, positions: positions, ramps: ramps, potential: prepared,
                                            intensityScale: 1, options: options, afterChunk: afterChunk, deliver: deliver)
    }

    /// The same through a `Potential` built on the GPU.
    package static func metalScanIntensities(spectrum: ComplexField, positions: Int,
                                             ramps: (Int) throws -> (x: ComplexField, y: ComplexField),
                                             through potential: Potential, beam: ElectronBeam,
                                             tilt: SIMD2<Double> = .zero, options: ExecutionOptions = .standard,
                                             afterChunk: (Int, Int, Int) throws -> Void = { _, _, _ in },
                                             deliver: (Int, [Double]) throws -> Void) throws {
        let engine = try MetalEngine.require()
        let prepared = try MetalMultislice.prepare(potential, beam: beam, tilt: tilt, options: options, engine: engine)
        try MetalMultislice.scanIntensities(spectrum: spectrum, positions: positions, ramps: ramps, potential: prepared,
                                            intensityScale: 1, options: options, afterChunk: afterChunk, deliver: deliver)
    }
}

/// The device buffers of one scan batch shape, reused by every batch of it: the probes' ramps, the two wave buffers and
/// the intensities (#61).
struct ScanBuffers {
    let batch: Int
    let rx: MPSGraphTensorData, rxBuffer: any MTLBuffer
    let ry: MPSGraphTensorData, ryBuffer: any MTLBuffer
    let psi: MPSGraphTensorData
    let other: MPSGraphTensorData
    let values: MPSGraphTensorData, valuesBuffer: any MTLBuffer

    init(batch b: Int, nx: Int, ny: Int, engine: MetalEngine) throws {
        batch = b
        (rx, rxBuffer) = try engine.tensor([b, nx, 1], .complexFloat32)
        (ry, ryBuffer) = try engine.tensor([b, 1, ny], .complexFloat32)
        psi = try engine.tensor([b, nx, ny], .complexFloat32).0
        other = try engine.tensor([b, nx, ny], .complexFloat32).0
        (values, valuesBuffer) = try engine.tensor([b, nx, ny], .float32)
    }
}
