import Foundation

public enum FramingError: Error, Equatable { case invalidHeader, invalidLength, oversizedMessage, invalidUTF8, truncatedMessage }

public struct ContentLengthFramer: Sendable {
    public let maxMessageSize: Int
    private var buffer = Data()
    public init(maxMessageSize: Int = 16 * 1024 * 1024) { self.maxMessageSize = maxMessageSize }

    public static func encode(_ value: Data) -> Data {
        var out = Data("Content-Length: \(value.count)\r\n\r\n".utf8); out.append(value); return out
    }
    public static func encode(_ envelope: WorkerEnvelope, encoder: JSONEncoder = JSONEncoder()) throws -> Data {
        try encode(encoder.encode(envelope))
    }
    public mutating func append(_ data: Data) throws -> [Data] {
        buffer.append(data); var messages: [Data] = []
        while true {
            guard let marker = buffer.range(of: Data("\r\n\r\n".utf8)) else { break }
            let header = buffer[..<marker.lowerBound]
            guard let headerText = String(data: header, encoding: .utf8), headerText.hasPrefix("Content-Length:") else { throw FramingError.invalidHeader }
            let parts = headerText.split(separator: ":", maxSplits: 1).map(String.init)
            guard parts.count == 2, parts[0].trimmingCharacters(in: .whitespaces) == "Content-Length", let length = Int(parts[1].trimmingCharacters(in: .whitespaces)), length >= 0 else { throw FramingError.invalidLength }
            guard length <= maxMessageSize else { throw FramingError.oversizedMessage }
            let bodyStart = marker.upperBound
            guard buffer.count - bodyStart >= length else { break }
            messages.append(Data(buffer[bodyStart..<(bodyStart + length)])); buffer.removeSubrange(0..<(bodyStart + length))
        }
        return messages
    }
    public mutating func finish() throws { if !buffer.isEmpty { throw FramingError.truncatedMessage } }
}
