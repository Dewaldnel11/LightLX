import Foundation

public struct RestorationStore: Sendable {
    public let url: URL
    public init(directory: URL? = nil) {
        let base = directory ?? FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0].appendingPathComponent("LightLX", isDirectory: true)
        self.url = base.appendingPathComponent("workbench.json")
    }
    public func load() -> WorkbenchSnapshot? { guard let data = try? Data(contentsOf: url), let snapshot = try? JSONDecoder().decode(WorkbenchSnapshot.self, from: data), snapshot.version == 1 else { return nil }; return snapshot }
    public func save(_ snapshot: WorkbenchSnapshot) throws {
        try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        let temp = url.deletingLastPathComponent().appendingPathComponent(".workbench.\(UUID().uuidString).tmp")
        try JSONEncoder().encode(snapshot).write(to: temp, options: .atomic)
        if FileManager.default.fileExists(atPath: url.path) {
            _ = try FileManager.default.replaceItemAt(url, withItemAt: temp, backupItemName: nil, options: .usingNewMetadataOnly)
        } else {
            try FileManager.default.moveItem(at: temp, to: url)
        }
    }
}
