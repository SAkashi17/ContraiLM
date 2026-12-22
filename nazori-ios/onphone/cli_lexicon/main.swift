// Mac 用。最終評価 X の work/check は上書きしない。
// cd nazori-ios/onphone && T=check_lexicon:cli_lexicon bash build_cli.sh
// ./work/check_lexicon            長さと順位のテスト
// ./work/check_lexicon --replay   開発データの 1 位を変更前の保存結果と照合
import Foundation

typealias Settings = SentenceReader.Settings
let short = SentenceReader.Candidate(reading: String(repeating: "ア", count: 14), surface: "短", readingScore: 0, totalScore: -3)
let long = SentenceReader.Candidate(reading: String(repeating: "イ", count: 15), surface: "長", readingScore: -1, totalScore: -2)
for draft in [false, true] {
    let original: Settings = draft ? .draft : .standard
    let fast = Settings.keyboard(isDraft: draft)
    precondition(original.shouldSearchLexicon([long]))
    precondition(fast.shouldSearchLexicon([]))
    precondition(fast.shouldSearchLexicon([short]))
    precondition(!fast.shouldSearchLexicon([long]))
    precondition(!fast.shouldSearchLexicon([short, long])) // 表記の点を加えた後の 1 位は長い方
    precondition(fast.beams == original.beams && fast.readings == original.readings && fast.surfaceBeams == original.surfaceBeams)
}
print("辞書検索の境界・順位・最終評価設定 OK")

struct Input: Decodable { let id, reading: String; let strokes: [[[Double]]] }
struct Saved: Decodable { let id: String; let cands: [[String]] }

func replay() throws {
    let model = URL(fileURLWithPath: "../Model")
    let reader = try SentenceReader(weights: model.appendingPathComponent("reader.bin"),
                                    vocabulary: model.appendingPathComponent("vocab.bin"),
                                    model: model.appendingPathComponent("model.gguf"),
                                    lexicon: model.appendingPathComponent("lexicon.bin"),
                                    processor: .gpu(batch: 64, compact: false))
    var changes = 0
    for group in ["golden_real", "short_all"] {
        let inputs = try JSONDecoder().decode([Input].self, from: Data(contentsOf: URL(fileURLWithPath: "work/\(group).json")))
        let saved = try JSONDecoder().decode([Saved].self, from: Data(contentsOf: URL(fileURLWithPath: "work/cur_\(group).json")))
        let byID = Dictionary(uniqueKeysWithValues: saved.map { ($0.id, $0.cands) })
        precondition(!inputs.isEmpty && Set(inputs.map(\.id)) == Set(byID.keys) && inputs.count == saved.count)
        var skipped = 0, same = 0, same3 = 0, hit = 0
        for input in inputs {
            let old = byID[input.id]!
            let new = try reader.read(input.strokes, settings: .keyboard(isDraft: false)).map { [$0.reading, $0.surface] }
            if !reader.lastSearchedLexicon { skipped += 1 }
            if !new.isEmpty && new.first == old.first { same += 1 }
            if new.prefix(3) == old.prefix(3) { same3 += 1 }
            if new.first?.first == input.reading.applyingTransform(.hiraganaToKatakana, reverse: false) { hit += 1 }
        }
        print("\(group) 合計 \(inputs.count)・辞書省略 \(skipped)・読み正解 \(hit)・1 位一致 \(same)・上位 3 件一致 \(same3)")
        changes += inputs.count - same
    }
    if changes > 0 { exit(1) }
}

if CommandLine.arguments.contains("--replay") { try replay() }
