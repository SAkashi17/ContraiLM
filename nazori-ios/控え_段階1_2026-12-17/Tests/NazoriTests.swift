import CoreGraphics
import XCTest

final class KeyboardGeometryTests: XCTestCase {
    /// 本人の iPhone の写真（横 1320 px）の寸法どおりの位置にキーがあるか。
    func testFullWidthMatchesPhoto() {
        let g = KeyboardGeometry(mode: .full, width: 440)          // 1320 px ＝ 440 pt（3 倍）
        let keys = Dictionary(uniqueKeysWithValues: KeyboardGeometry.letterKeys.map { ($0.letter, g.frame(of: $0)) })
        assert(keys["q"]!, x0: 20, x1: 130, top: 17)
        assert(keys["p"]!, x0: 1190, x1: 1300, top: 17)
        assert(keys["a"]!, x0: 20, x1: 130, top: 17 + 168)         // a は q の真下
        assert(keys["-"]!, x0: 1190, x1: 1300, top: 17 + 168)
        assert(keys["z"]!, x0: 215, x1: 325, top: 17 + 336)        // 1.5 キーずれる
        assert(g.frame(of: .shift)!, x0: 20, x1: 170, top: 17 + 336)
        assert(g.frame(of: .delete)!, x0: 1150, x1: 1300, top: 17 + 336)
        assert(g.frame(of: .space)!, x0: 344, x1: 975, top: 17 + 504)
        XCTAssertNil(g.frame(of: .chevron))
        XCTAssertNil(g.frame(of: .globe))
    }

    func testRightHandMatchesPhoto() {
        let g = KeyboardGeometry(mode: .right, width: 440)
        assert(g.frame(of: KeyboardGeometry.letterKeys[0]), x0: 366, x1: 444, top: 17)
    }

    /// どの形・どの幅でも、キーの中心が整数の座標になり、逆に戻せるか。
    func testKeyCentersAreIntegers() {
        for mode in KeyboardMode.allCases {
            for width in [375.0, 393, 440] {
                let g = KeyboardGeometry(mode: mode, width: width)
                for key in KeyboardGeometry.letterKeys {
                    let frame = g.frame(of: key)
                    let p = g.keyUnits(CGPoint(x: frame.midX, y: frame.midY))
                    XCTAssertEqual(p.x, key.x, accuracy: 1e-9)
                    XCTAssertEqual(p.y, key.y, accuracy: 1e-9)
                    XCTAssertEqual(g.point(x: key.x, y: key.y).x, frame.midX, accuracy: 1e-9)
                    XCTAssertNil(g.functionKey(at: CGPoint(x: frame.midX, y: frame.midY)))
                }
            }
        }
    }

    func testFunctionKeys() {
        let g = KeyboardGeometry(mode: .full, width: 440, showsGlobe: true)
        for key in FunctionKey.allCases where key != .chevron {
            let frame = g.frame(of: key)!
            XCTAssertEqual(g.functionKey(at: CGPoint(x: frame.midX, y: frame.midY)), key)
        }
    }

    private func assert(_ r: CGRect, x0: Double, x1: Double, top: Double, line: UInt = #line) {
        XCTAssertEqual(r.minX * 3, x0, accuracy: 1e-6, line: line)
        XCTAssertEqual(r.maxX * 3, x1, accuracy: 1e-6, line: line)
        XCTAssertEqual(r.minY * 3, top, accuracy: 1e-6, line: line)
        XCTAssertEqual(r.height * 3, 134, accuracy: 1e-6, line: line)
    }
}

final class StrokeSessionTests: XCTestCase {
    private let geometry = KeyboardGeometry(mode: .full, width: 440)

    func testStrokesAccumulateUntilConfirm() throws {
        var s = StrokeSession()
        draw(&s, [(4, 0, 10.0), (4, 1, 10.2)])
        draw(&s, [(0, 1, 11.0), (0, 1, 11.1)])
        XCTAssertEqual(s.pieces.map(\.piece), [1, 2])
        XCTAssertEqual(s.pieces.map(\.tap), [false, true])
        XCTAssertEqual(s.pieces[1].start_s, 1.0, accuracy: 1e-9)
        XCTAssertEqual(s.pieces[1].points.map { $0[2] }, [0, 0.1])          // t は、その線の始まりから

        let input = try XCTUnwrap(s.confirm(geometry: geometry, at: 12))
        XCTAssertEqual(input.accepted.count, 2)
        XCTAssertEqual(input.layout, "iphone-ja-v1")
        XCTAssertFalse(s.hasPieces)
        XCTAssertNil(s.confirm(geometry: geometry, at: 13))
    }

    func testUndoRemovesOnlyTheLastStrokeAndKeepsARecord() throws {
        var s = StrokeSession()
        draw(&s, [(0, 0, 1.0), (1, 0, 1.1)])
        draw(&s, [(5, 0, 2.0), (6, 0, 2.1)])
        s.undoLast(at: 2.5)
        draw(&s, [(7, 0, 3.0), (8, 0, 3.1)])
        let input = try XCTUnwrap(s.confirm(geometry: geometry, at: 4))
        XCTAssertEqual(input.attempts.map(\.status), [.accepted, .undone, .accepted])
        XCTAssertEqual(input.accepted.map { $0.points[0][0] }, [0, 7])
    }

    func testPointsWithoutProgressInTimeAreDropped() {
        var s = StrokeSession()
        draw(&s, [(0, 0, 1.0), (0.5, 0, 1.0), (1, 0, 1.2)])
        XCTAssertEqual(s.pieces[0].points.count, 2)
    }

    func testConfirmDoesNothingWhileTracing() {
        var s = StrokeSession()
        draw(&s, [(0, 0, 1.0), (1, 0, 1.1)])
        s.begin(at: 2)
        XCTAssertNil(s.confirm(geometry: geometry, at: 2.1))
        XCTAssertTrue(s.hasPieces)
    }

    private func draw(_ s: inout StrokeSession, _ points: [(Double, Double, Double)]) {
        s.begin(at: points[0].2)
        for p in points { s.append(x: p.0, y: p.1, at: p.2) }
        s.end(type: "up", at: points.last!.2)
    }
}

final class PlaceholderTextTests: XCTestCase {
    func testNearestKeyOfEveryCenter() {
        for key in KeyboardGeometry.letterKeys {
            XCTAssertEqual(PlaceholderText.nearestKey(x: key.x, y: key.y), key.letter)
        }
    }

    func testKeysAlongALineIncludeKeysBetweenSparsePoints() {
        XCTAssertEqual(PlaceholderText.keys(along: [[0, 0, 0], [4, 0, 0.1]]), "qwert")
        XCTAssertEqual(PlaceholderText.keys(along: [[2, 0, 0]]), "e")
    }
}
