//
//  SimulatoMemory.swift
//  Role: the memory a result may take when the caller does not say (`memoryLimit`), one rule for every function that asks.
//

import Foundation

public enum SimulatoMemory {
    /// Half of the machine's memory [bytes], the default of every `memoryLimit`. An iPad gives an app less than the machine
    /// has, so an app there passes its own. A limit counts the result: a scan's detector sums and positions,
    /// a resampled image as its complex working array of 16 bytes a point. What a calculation works with comes on top:
    /// for a scan with detectors about as much again, the waves under way (up to `ExecutionOptions.scanChunkBytes` on the
    /// CPU, up to about twice `metalBatchBytes` on the GPU), and the prepared potential. A run holds that while it scans; a
    /// paused run keeps it until `releasePreparation()` is called, or until it goes on and then finishes or is cancelled.
    public static var defaultLimit: Int { Int(ProcessInfo.processInfo.physicalMemory / 2) }
}
