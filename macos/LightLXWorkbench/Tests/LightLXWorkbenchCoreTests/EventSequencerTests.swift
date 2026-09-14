import XCTest
@testable import LightLXWorkbenchCore

final class EventSequencerTests: XCTestCase {
    private func e(_ n: Int, _ type: String = "chat.token") -> WorkerEvent { WorkerEvent(type: type, requestID: "1", sessionID: "s", sequence: n, payload: nil) }
    func testBuffersAndDeduplicates() throws { var s = EventSequencer(); XCTAssertEqual(try s.accept(e(1)).map(\.sequence), [1]); XCTAssertEqual(try s.accept(e(3)), []); XCTAssertEqual(try s.accept(e(2)).map(\.sequence), [2,3]); XCTAssertEqual(try s.accept(e(2)), []) }
    func testGapFails() { var s = EventSequencer(maxGap: 1); XCTAssertThrowsError(try s.accept(e(4))) }
}
