//
//  SimulatoMemory.swift
//  Role: the memory a result may take when the caller does not say (`memoryLimit`), one rule for every function that asks.
//

import Foundation

public enum SimulatoMemory {
    /// Half of the machine's memory [bytes], the default of every `memoryLimit`. An iPad gives an app less than the machine
    /// has, so an app there passes its own. A limit counts the result: a scan's detector sums and positions,
    /// a resampled image as its complex working array of 16 bytes a point. What a calculation works with comes on top:
    /// for a scan with detectors about as much again, the waves under way (`ExecutionOptions.scanChunkBytes` on the CPU,
    /// `metalBatchBytes` on the GPU), and the prepared potential, which a run holds while it scans and a paused run keeps
    /// until it goes on and is done, is cancelled, or `releasePreparation()` is called.
    public static var defaultLimit: Int { Int(ProcessInfo.processInfo.physicalMemory / 2) }
}
