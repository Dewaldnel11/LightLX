import Foundation

public enum JSONValue: Codable, Equatable, Sendable {
    case null, bool(Bool), number(Double), string(String), array([JSONValue]), object([String: JSONValue])

    public init(from decoder: Decoder) throws {
        let c = try decoder.singleValueContainer()
        if c.decodeNil() { self = .null }
        else if let v = try? c.decode(Bool.self) { self = .bool(v) }
        else if let v = try? c.decode(Double.self) { self = .number(v) }
        else if let v = try? c.decode(String.self) { self = .string(v) }
        else if let v = try? c.decode([JSONValue].self) { self = .array(v) }
        else { self = .object(try c.decode([String: JSONValue].self)) }
    }
    public func encode(to encoder: Encoder) throws {
        var c = encoder.singleValueContainer()
        switch self {
        case .null: try c.encodeNil()
        case .bool(let v): try c.encode(v)
        case .number(let v): try c.encode(v)
        case .string(let v): try c.encode(v)
        case .array(let v): try c.encode(v)
        case .object(let v): try c.encode(v)
        }
    }
}

public extension JSONValue {
    subscript(key: String) -> JSONValue? {
        guard case .object(let values) = self else { return nil }
        return values[key]
    }
    var textValue: String {
        switch self { case .null: return "—"; case .bool(let value): return String(value); case .number(let value): return String(value); case .string(let value): return value; case .array(let values): return values.map(\.textValue).joined(separator: ", "); case .object(let values): return values.map { "\($0.key): \($0.value.textValue)" }.joined(separator: ", ") }
    }
    var intValue: Int? {
        guard case .number(let value) = self else { return nil }
        return Int(value)
    }
}

public struct WorkerError: Codable, Equatable, Sendable, Error {
    public let code: Int
    public let message: String
    public let data: JSONValue?
}

public struct WorkerEnvelope: Codable, Equatable, Sendable {
    public let jsonrpc: String
    public let id: Int64?
    public let method: String?
    public let params: JSONValue?
    public let result: JSONValue?
    public let error: WorkerError?

    public init(id: Int64? = nil, method: String? = nil, params: JSONValue? = nil, result: JSONValue? = nil, error: WorkerError? = nil) {
        self.jsonrpc = "2.0"; self.id = id; self.method = method; self.params = params; self.result = result; self.error = error
    }
    enum CodingKeys: String, CodingKey { case jsonrpc, id, method, params, result, error }
    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let version = try c.decode(String.self, forKey: .jsonrpc)
        guard version == "2.0" else { throw DecodingError.dataCorruptedError(forKey: .jsonrpc, in: c, debugDescription: "unsupported JSON-RPC version") }
        jsonrpc = version; id = try c.decodeIfPresent(Int64.self, forKey: .id); method = try c.decodeIfPresent(String.self, forKey: .method)
        params = try c.decodeIfPresent(JSONValue.self, forKey: .params); result = try c.decodeIfPresent(JSONValue.self, forKey: .result); error = try c.decodeIfPresent(WorkerError.self, forKey: .error)
    }
}

public struct WorkerEvent: Codable, Equatable, Sendable {
    public let type: String
    public let requestID: String?
    public let sessionID: String?
    public let sequence: Int
    public let payload: JSONValue?
    enum CodingKeys: String, CodingKey { case type, requestID, sessionID, sequence = "seq", payload }
    public init(type: String, requestID: String?, sessionID: String?, sequence: Int, payload: JSONValue?) { self.type = type; self.requestID = requestID; self.sessionID = sessionID; self.sequence = sequence; self.payload = payload }
    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self); type = try c.decode(String.self, forKey: .type); sessionID = try c.decodeIfPresent(String.self, forKey: .sessionID); sequence = try c.decode(Int.self, forKey: .sequence); payload = try c.decodeIfPresent(JSONValue.self, forKey: .payload)
        if let string = try c.decodeIfPresent(String.self, forKey: .requestID) { requestID = string }
        else if let number = try c.decodeIfPresent(Int64.self, forKey: .requestID) { requestID = String(number) }
        else { requestID = nil }
    }
}

public enum WorkerState: Equatable, Sendable { case starting, ready, stopped, failed(String) }

public struct WorkbenchSnapshot: Codable, Equatable, Sendable {
    public var version: Int = 1
    public var workspace: String?
    public var modelConnectionID: String?
    public var sessionID: String?
    public var sidebarVisible = true
    public var inspectorVisible = true
    public var sidebarWidth: Double = 250
    public var inspectorWidth: Double = 320
    public var trustMode = "ask"
    public var composerDraft = ""
    public var workspaceBookmark: Data?
    public var modelLibraryBookmark: Data?
    public var localModelBookmark: Data?
    public var migrationDismissed: Bool? = false
    public init() {}
}

public struct ReadinessInfo: Equatable, Sendable {
    public let architecture: String
    public let pythonVersion: String
    public let memoryBytes: Int64
    public let diskAvailableBytes: Int64
    public let missingModules: [String]
    public let supported: Bool

    public init(_ value: JSONValue?) {
        guard case .object(let fields) = value else {
            architecture = "unknown"
            pythonVersion = "unknown"
            memoryBytes = 0
            diskAvailableBytes = 0
            missingModules = []
            supported = false
            return
        }
        if case .string(let value)? = fields["architecture"] { architecture = value } else { architecture = "unknown" }
        if case .string(let value)? = fields["python"] { pythonVersion = value } else { pythonVersion = "unknown" }
        if case .number(let value)? = fields["memoryBytes"] { memoryBytes = Int64(value) } else { memoryBytes = 0 }
        if case .number(let value)? = fields["diskAvailableBytes"] { diskAvailableBytes = Int64(value) } else { diskAvailableBytes = 0 }
        if case .bool(let value)? = fields["supported"] { supported = value } else { supported = false }
        if case .object(let modules)? = fields["modules"] {
            missingModules = modules.compactMap { name, availability in
                if case .bool(false) = availability { return name }
                return nil
            }.sorted()
        } else {
            missingModules = []
        }
    }
}
