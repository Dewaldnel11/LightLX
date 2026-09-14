import XCTest
@testable import LightLXWorkbenchCore

final class RestorationTests: XCTestCase {
    func testRoundTripAndCorruptFallback() throws { let dir = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString); let store = RestorationStore(directory: dir); var s = WorkbenchSnapshot(); s.workspace = "/tmp/project"; s.trustMode = "auto"; try store.save(s); XCTAssertEqual(store.load(), s); try Data("bad".utf8).write(to: store.url); XCTAssertNil(store.load()) }
}
