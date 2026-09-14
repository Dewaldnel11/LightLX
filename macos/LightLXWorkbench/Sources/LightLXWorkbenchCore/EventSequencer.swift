import Foundation

public struct SequenceGapError: Error, Equatable { public let expected: Int; public let received: Int }

public struct EventSequencer: Sendable {
    private var next = 1
    private var pending: [Int: WorkerEvent] = [:]
    private let maxGap: Int
    public init(maxGap: Int = 32) { self.maxGap = maxGap }
    public mutating func accept(_ event: WorkerEvent) throws -> [WorkerEvent] {
        guard event.sequence > 0 else { return [] }
        if event.sequence < next { return [] }
        if event.sequence > next { pending[event.sequence] = event; if event.sequence - next > maxGap { throw SequenceGapError(expected: next, received: event.sequence) }; return [] }
        var result = [event]; next += 1
        while let e = pending.removeValue(forKey: next) { result.append(e); next += 1 }
        if event.type.hasSuffix("completed") || event.type.hasSuffix("cancelled") { pending.removeAll(); next = 1 }
        return result
    }
    public mutating func reset() { next = 1; pending.removeAll() }
}
