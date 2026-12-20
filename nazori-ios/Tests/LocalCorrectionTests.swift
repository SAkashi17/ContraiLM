import XCTest

final class LocalCorrectionTests: XCTestCase {
    private let subject = Reading(kana: "ワタシハキョウハイク", text: "私は今日は行く")
    private let other = Reading(kana: "ワタシガキョウハイク", text: "私が今日は行く")

    func testRepeatedParticleAndCandidateDeduplication() {
        let edits = LocalCorrection.options(for: subject, among: [subject, other])
        XCTAssertEqual(edits.map(\.text), ["私が今日は行く", "私は今日が行く"])
        XCTAssertEqual(Set(edits.map(\.label)).count, 2)
        XCTAssertTrue(edits[1].label.contains("5文字目"))
    }

    func testOnlyVisibleKanaAreChanged() {
        let r = Reading(kana: "ハナガサク", text: "花が咲く")
        XCTAssertEqual(LocalCorrection.options(for: r, among: []).map(\.text), ["花は咲く"])
        let k = Reading(kana: "ガ", text: "🍏ガ")
        XCTAssertEqual(LocalCorrection.options(for: k, among: []).first?.text, "🍏ハ")
    }

    func testGeminationWithKanaAndKanji() {
        for (short, long) in [("きて", "きって"), ("来て", "切って"), ("してきて", "してきって")] {
            let a = Reading(kana: "キテ", text: short), b = Reading(kana: "キッテ", text: long)
            XCTAssertEqual(LocalCorrection.options(for: a, among: [a, b]).map(\.text), [long])
            XCTAssertEqual(LocalCorrection.options(for: b, among: [a, b]).map(\.text), [short])
        }
    }

    func testNoUnrelatedOrEmptyEdits() {
        let a = Reading(kana: "キテ", text: "来て")
        let wrong = [Reading(kana: "ミル", text: "見る"), Reading(kana: "キッテ", text: "関係のない文"),
                     Reading(kana: "キ", text: ""), Reading(kana: "キテ", text: "着て")]
        XCTAssertTrue(LocalCorrection.options(for: a, among: wrong).isEmpty)
    }

    func testPracticeExamplesAndInsertionLabels() {
        let first = Reading(kana: "ワタシガデンシャデイキマス", text: "私が電車で行きます")
        let second = Reading(kana: "キョウハカゼハツヨイ", text: "今日は風は強い")
        let third = Reading(kana: "カミヲキテクダサイ", text: "紙を来てください")
        let corrected = Reading(kana: "カミヲキッテクダサイ", text: "紙を切ってください")
        XCTAssertEqual(LocalCorrection.options(for: first, among: []).first?.text, "私は電車で行きます")
        XCTAssertEqual(LocalCorrection.options(for: second, among: []).last?.text, "今日は風が強い")
        XCTAssertEqual(LocalCorrection.options(for: third, among: [corrected]).first?.text, corrected.text)
        let short = Reading(kana: "キテ", text: "きて"), long = Reading(kana: "キッテ", text: "きって")
        XCTAssertEqual(LocalCorrection.options(for: short, among: [long]).first?.label, "2文字目  きて → き【っ】て")
        XCTAssertEqual(LocalCorrection.options(for: long, among: [short]).first?.label, "2文字目  き【っ】て → きて")
    }

    func testPreviewUndoAndClear() throws {
        var c = Conversion()
        let seq = c.request()
        XCTAssertTrue(c.receive(.success([other, subject]), seq: seq))
        c.selectNext()
        let before = c
        let edit = try XCTUnwrap(c.corrections.last)
        XCTAssertTrue(c.preview(edit, seq: seq))
        XCTAssertEqual(c.current?.text, "私は今日が行く")
        XCTAssertTrue(c.hasCorrection)
        XCTAssertTrue(c.corrections.isEmpty)
        c.undoCorrection()
        XCTAssertEqual(c, before)
        XCTAssertTrue(c.preview(edit, seq: seq))
        c.clear()
        XCTAssertNil(c.current)
        XCTAssertFalse(c.hasCorrection)
    }

    func testStaleMenuCannotEditNextInput() throws {
        var c = Conversion()
        let seq = c.request()
        XCTAssertTrue(c.receive(.success([subject]), seq: seq))
        let edit = try XCTUnwrap(c.corrections.first)
        let next = c.request()
        XCTAssertTrue(c.corrections.isEmpty)
        XCTAssertFalse(c.preview(edit, seq: seq))
        XCTAssertTrue(c.receive(.success([subject]), seq: next))
        XCTAssertFalse(c.preview(edit, seq: seq))
        XCTAssertEqual(c.current, subject)
    }
}
