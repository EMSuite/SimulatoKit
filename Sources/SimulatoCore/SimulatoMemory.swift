//
//  SimulatoMemory.swift
//  Role: the memory a result may take when the caller does not say (`memoryLimit`), one rule for every function that asks.
//

import Foundation

public enum SimulatoMemory {
    /// Half of the machine's memory [bytes], the default of every `memoryLimit`. An iPad gives an app less than the machine
    /// has, so an app there passes its own. A limit counts the result alone, an image as its complex working array of
    /// 16 bytes a point; the copies a calculation works with come on top, for a scan with detectors about as much again.
    public static var defaultLimit: Int { Int(ProcessInfo.processInfo.physicalMemory / 2) }
}
