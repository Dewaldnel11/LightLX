import XCTest
@testable import LightLXWorkbenchCore

final class FramingTests: XCTestCase {
    func testSplitAndConcatenatedFrames() throws {
        var f = ContentLengthFramer(); let a = ContentLengthFramer.encode(Data("hello\n世界".utf8)); let b = ContentLengthFramer.encode(Data("second".utf8)); let all = a + b
        XCTAssertEqual(try f.append(all.prefix(5)), []); XCTAssertEqual(try f.append(all.dropFirst(5)), [Data("hello\n世界".utf8), Data("second".utf8)])
    }
    func testRejectsOversizedMessage() { var f = ContentLengthFramer(maxMessageSize: 2); XCTAssertThrowsError(try f.append(Data("Content-Length: 3\r\n\r\nabc".utf8))) }
}
