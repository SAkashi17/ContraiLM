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
        assert(g.frame(of: .emoji)!, x0: 181.5, x1: 325, top: 17 + 504)
        let numbers = Dictionary(uniqueKeysWithValues: g.characterKeys(.numbers).map { ($0.label, $0.frame) })
        assert(numbers["1"]!, x0: 20, x1: 130, top: 17)
        assert(numbers["。"]!, x0: 215, x1: 377, top: 17 + 336)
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
        for key in FunctionKey.allCases where key != .chevron && key != .emoji {      // 顔文字のキーは、地球儀のキーが要らないときだけ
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

    /// キー半分より動かない指は、線ではなく、キーを 1 つ押しただけ。
    func testTapIsNotKeptAsAStroke() {
        var s = StrokeSession()
        draw(&s, [(4, 0, 1.0), (4, 1, 1.2)])
        XCTAssertFalse(s.dropTap())
        draw(&s, [(0, 1, 2.0), (0.3, 1.2, 2.1)])
        XCTAssertTrue(s.dropTap())
        XCTAssertEqual(s.pieces.count, 1)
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

final class ConversionTests: XCTestCase {
    private func readings(_ texts: String...) -> [Reading] { texts.map { Reading(kana: "", text: $0) } }

    func testOnlyTheNewestAnswerIsUsed() {
        var c = Conversion()
        let first = c.request(), second = c.request()
        XCTAssertFalse(c.receive(.success(readings("古い")), seq: first))
        XCTAssertNil(c.current?.text)
        XCTAssertTrue(c.receive(.success(readings("今日は雨", "京は雨")), seq: second))
        XCTAssertEqual(c.candidates.map(\.text), ["今日は雨", "京は雨"])
        XCTAssertEqual(c.current?.text, "今日は雨")
    }

    func testAnswerToAConfirmedSentenceIsIgnored() {
        var c = Conversion()
        let old = c.request()
        c.clear()
        XCTAssertFalse(c.receive(.success(readings("前の文")), seq: old))
        let next = c.request()
        XCTAssertGreaterThan(next, old)
        XCTAssertFalse(c.receive(.success(readings("前の文")), seq: old))
        XCTAssertNil(c.current?.text)
    }

    func testNextCandidateGoesAround() {
        var c = Conversion()
        _ = c.receive(.success(readings("a", "b")), seq: c.request())
        c.selectNext()
        XCTAssertEqual(c.current?.text, "b")
        c.selectNext()
        XCTAssertEqual(c.current?.text, "a")
        c.select(5)
        XCTAssertEqual(c.current?.text, "a")
    }

    /// 読めなかったときは、理由を出し、前の線で読んだ候補を残さない。
    func testFailureDropsOldCandidates() {
        var c = Conversion()
        _ = c.receive(.success(readings("a")), seq: c.request())
        let seq = c.request()
        XCTAssertEqual(c.current?.text, "a")                                       // 返事が届くまでは見せておく
        c.confirmWhenReady()
        XCTAssertTrue(c.receive(.failure(.tooLong), seq: seq))
        XCTAssertNil(c.current?.text)
        XCTAssertFalse(c.confirmsWhenReady)
        XCTAssertEqual(c.problem, ReaderError.tooLong.message)
        _ = c.request()
        XCTAssertNil(c.problem)
    }

    func testConfirmWhenReadyOnlyWhileWaiting() {
        var c = Conversion()
        c.confirmWhenReady()
        XCTAssertFalse(c.confirmsWhenReady)
        _ = c.request()
        c.confirmWhenReady()
        XCTAssertTrue(c.confirmsWhenReady)
        c.keepGoing()
        XCTAssertFalse(c.confirmsWhenReady)
    }

    /// 1 文字消したあとは、残した文だけになり、読み取り中だった答えは使わない。
    func testShortenKeepsOnlyTheRemainingText() {
        var c = Conversion()
        _ = c.receive(.success(readings("今日は雨", "京は雨")), seq: c.request())
        let old = c.request()
        c.shorten(to: "今日は")
        XCTAssertEqual(c.candidates.map(\.text), ["今日は"])
        XCTAssertFalse(c.isWaiting)
        XCTAssertFalse(c.receive(.success(readings("今日は雨だ")), seq: old))
        XCTAssertEqual(c.current?.text, "今日は")
    }

    /// 打った文字：打ったままのかなをすぐ見せ、変換はその後ろに並ぶ。
    func testTypedTextComesFirst() {
        var c = Conversion()
        let old = c.type("きよ"), seq = c.type("きょう")
        XCTAssertEqual(c.current?.text, "きょう")
        XCTAssertFalse(c.receive(["清"], seq: old))
        XCTAssertTrue(c.receive(["今日", "きょう", "京", "今日"], seq: seq))
        XCTAssertEqual(c.candidates.map(\.text), ["きょう", "今日", "京"])
        XCTAssertEqual(c.current?.text, "きょう")
        XCTAssertFalse(c.isChoosing)
    }

    /// 答えが出る前に空白のキーを押したら、出たときに最初の変換を選ぶ。
    func testSelectWhenReady() {
        var c = Conversion()
        let seq = c.type("きょう")
        c.selectWhenReady()
        XCTAssertTrue(c.receive(["今日", "京"], seq: seq))
        XCTAssertEqual(c.current?.text, "今日")
        XCTAssertTrue(c.isChoosing)
        _ = c.type("きょうは")
        XCTAssertFalse(c.isChoosing)
        XCTAssertFalse(c.selectsWhenReady)
    }
}

final class RomajiInputTests: XCTestCase {
    private func typed(_ s: String) -> RomajiInput {
        var r = RomajiInput()
        s.forEach { r.type($0) }
        return r
    }

    func testSpellings() {
        for (letters, kana) in [("konnnichiha", "こんにちは"), ("mohaya", "もはや"), ("kyouhaiitenki", "きょうはいいてんき"), ("kitte", "きって"), ("matcha", "まっちゃ"), ("zyugyou", "じゅぎょう"),
                                ("ra-menn", "らーめん"), ("kennkyuu", "けんきゅう"), ("kenkyuu", "けんきゅう"), ("kinnyoubi", "きんようび"), ("fairu", "ふぁいる"), ("thi-", "てぃー"), ("wo", "を"),
                                ("sinnyaku", "しんやく"), ("xtu", "っ"), ("shasha", "しゃしゃ"), ("vaiorinn", "ゔぁいおりん"), ("jya", "じゃ"), ("konyaku", "こにゃく")] {
            XCTAssertEqual(typed(letters).text, kana, letters)
            XCTAssertTrue(typed(letters).rest.isEmpty, letters)
        }
    }

    func testUnfinishedLetters() {
        XCTAssertEqual(typed("hon").text, "ほn")
        XCTAssertEqual(typed("hon").finished, "ほん")
        XCTAssertEqual(typed("kyouk").text, "きょうk")
        XCTAssertEqual(typed("kyouk").finished, "きょうk")
        XCTAssertEqual(typed("kky").text, "っky")
        XCTAssertEqual(typed("kt").text, "kt")
    }

    func testDeleteGoesBackOneCharacter() {
        var r = typed("kyoukk")
        r.deleteLast()
        XCTAssertEqual(r.text, "きょうっ")
        r.deleteLast()
        r.deleteLast()
        XCTAssertEqual(r.text, "きょ")
        r.deleteLast()
        XCTAssertEqual(r.text, "き")
        r.deleteLast()
        r.deleteLast()
        XCTAssertTrue(r.isEmpty)
    }
}
