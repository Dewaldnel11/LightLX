import Foundation
import Security

public protocol CredentialStoring: Sendable {
    func read(account: String) -> String?
    func write(_ secret: String, account: String)
    func delete(account: String)
}

public final class InMemoryCredentialStore: CredentialStoring, @unchecked Sendable {
    private let lock = NSLock()
    private var secrets: [String: String] = [:]

    public init(initial: [String: String] = [:]) {
        self.secrets = initial
    }

    public func read(account: String) -> String? {
        lock.withLock { secrets[account] }
    }

    public func write(_ secret: String, account: String) {
        lock.withLock { secrets[account] = secret }
    }

    public func delete(account: String) {
        lock.withLock { _ = secrets.removeValue(forKey: account) }
    }
}

public struct KeychainCredentialStore: CredentialStoring, Sendable {
    public let service: String

    public init(service: String = "com.lightlx.workbench") {
        self.service = service
    }

    public func read(account: String) -> String? {
        let query: [CFString: Any] = [
            kSecClass: kSecClassGenericPassword,
            kSecAttrService: service,
            kSecAttrAccount: account,
            kSecReturnData: true,
            kSecMatchLimit: kSecMatchLimitOne,
        ]
        var item: CFTypeRef?
        let status = SecItemCopyMatching(query as CFDictionary, &item)
        guard status == errSecSuccess, let data = item as? Data else { return nil }
        return String(data: data, encoding: .utf8)
    }

    public func write(_ secret: String, account: String) {
        guard let data = secret.data(using: .utf8) else { return }
        let query: [CFString: Any] = [
            kSecClass: kSecClassGenericPassword,
            kSecAttrService: service,
            kSecAttrAccount: account,
        ]
        let attributes: [CFString: Any] = [
            kSecValueData: data,
        ]
        let updateStatus = SecItemUpdate(query as CFDictionary, attributes as CFDictionary)
        if updateStatus == errSecItemNotFound {
            var addQuery = query
            addQuery[kSecValueData] = data
            _ = SecItemAdd(addQuery as CFDictionary, nil)
        }
    }

    public func delete(account: String) {
        let query: [CFString: Any] = [
            kSecClass: kSecClassGenericPassword,
            kSecAttrService: service,
            kSecAttrAccount: account,
        ]
        _ = SecItemDelete(query as CFDictionary)
    }
}
