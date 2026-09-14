import XCTest
@testable import LightLXWorkbenchCore

final class WorkerProtocolTests: XCTestCase {
    func testMultilineRequestRoundTrip() throws {
        let request = WorkerEnvelope(id: 7, method: "chat.send", params: .object(["text": .string("one\ntwo")]))
        let decoded = try JSONDecoder().decode(WorkerEnvelope.self, from: JSONEncoder().encode(request))
        XCTAssertEqual(decoded, request)
    }
    func testRejectsWrongVersion() {
        XCTAssertThrowsError(try JSONDecoder().decode(WorkerEnvelope.self, from: Data(#"{"jsonrpc":"1.0"}"#.utf8)))
    }
}
