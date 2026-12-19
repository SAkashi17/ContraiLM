// Mac 用の対比較。正解の読みを参照するのは探索と計測が済んだ後だけ。
import Foundation

typealias H = SentenceReader.Hypothesis
typealias Settings = SentenceReader.Settings
typealias Step = (found: [H], seed: Int, kept: [H], live: [H], done: [H])
var trace: [Step] = []
var beforeDictionary: [String] = []
var searchMS = 0.0
func elapsed(_ t: UInt64) -> Double { Double(DispatchTime.now().uptimeNanoseconds - t) / 1e6 }

struct Input: Decodable { let id, reading: String; let strokes: [[[Double]]] }
struct Saved: Decodable { let id: String; let cands: [[String]] }
struct Sample: Codable {
    let number: Int
    let early, first: Bool
    let ms, search: Double
    let rank, before, edits: Int
    let outsideKept, outsideGold: Int
    let lostAt: String
    let sameTop, sameList: Bool
}

func distance(_ a: String, _ b: String) -> Int {
    var costs = Array(0...b.count)
    for (i, x) in a.enumerated() {
        var row = [i+1]
        for (j, y) in b.enumerated() {
            row.append(min(row[j]+1, costs[j+1]+1, costs[j] + (x == y ? 0 : 1)))
        }
        costs = row
    }
    return costs.last!
}

// 追跡対象は正解の読みと区切りに続くバイト列。未完成の UTF-8 も残す。
func elimination(_ gold: String, early: Bool) -> (kind: String, step: Int) {
    let target = Array((gold + "\u{EE01}").utf8)
    func possible(_ h: H) -> Bool { h.isComplete ? h.reading == gold : target.starts(with: h.bytes) }
    if beforeDictionary.contains(gold) { return ("present", trace.count) }
    for (i, row) in trace.enumerated() {
        if row.live.contains(where: possible) || row.done.contains(where: possible) { continue }
        // 正解が既に完成し、後から完成した別の読みで 4 件の枠を追われた場合もある。
        if i > 0 && trace[i-1].done.contains(where: possible) { return ("readings", i+1) }
        if !early && !row.found.prefix(row.seed).contains(where: possible) { return ("lm", i+1) }
        if !row.kept.contains(where: possible) { return ("beam", i+1) }
        return (row.kept.contains { possible($0) && $0.isComplete } ? "readings" : "margin", i+1)
    }
    return ("stop", trace.count)
}

func sample(_ reader: SentenceReader, _ input: Input, _ number: Int, _ saved: Saved, early: Bool, first: Bool) throws -> Sample {
    var settings = Settings.standard
    settings.earlyTrajectory = early
    trace.removeAll(keepingCapacity: true)
    let start = DispatchTime.now().uptimeNanoseconds
    let choices = try reader.read(input.strokes, settings: settings)
    let ms = elapsed(start)
    precondition(!choices.isEmpty)
    let gold = input.reading.applyingTransform(.hiraganaToKatakana, reverse: false)!
    let target = Array((gold + "\u{EE01}").utf8)
    let list = choices.map { [$0.reading, $0.surface] }
    func possible(_ h: H) -> Bool { h.isComplete ? h.reading == gold : target.starts(with: h.bytes) }
    let raw = (beforeDictionary.firstIndex(of: gold) ?? -1) + 1
    let lost = elimination(gold, early: early).kind
    var outside = 0, outsideGold = 0
    for row in trace {
        let extra = row.found.dropFirst(row.seed)
        if !extra.isEmpty {
            for c in row.kept where extra.contains(where: { $0.parent == c.parent && $0.tokens == c.tokens && $0.endsWithoutSeparator == c.endsWithoutSeparator }) {
                outside += 1
                if possible(c) { outsideGold += 1 }
            }
        }
    }
    return Sample(number: number, early: early, first: first, ms: ms, search: searchMS,
                  rank: (choices.firstIndex { $0.reading == gold } ?? -1) + 1, before: raw,
                  edits: distance(gold, choices[0].reading), outsideKept: outside, outsideGold: outsideGold,
                  lostAt: lost, sameTop: list.first == saved.cands.first, sameList: list == saved.cands)
}

func compare(_ reader: SentenceReader, _ folder: URL, _ smoke: Bool) throws {
    for group in ["golden_real", "short_all"] {
        let inputs = try JSONDecoder().decode([Input].self, from: Data(contentsOf: URL(fileURLWithPath: "work/\(group).json")))
        let saved = try JSONDecoder().decode([Saved].self, from: Data(contentsOf: URL(fileURLWithPath: "work/cur_\(group).json")))
        let old = Dictionary(uniqueKeysWithValues: saved.map { ($0.id, $0) })
        precondition(inputs.count == (group == "golden_real" ? 180 : 250) && old.keys.count == inputs.count && Set(old.keys) == Set(inputs.map(\.id)))
        let url = folder.appendingPathComponent(group + ".json")
        precondition(!FileManager.default.fileExists(atPath: url.path))
        var rows: [Sample] = []
        let n = smoke ? 6 : inputs.count
        // 別の線で両方式を予熱。同じ線の直後に同じ入力を与えると、モデルが入力計算を再利用する。
        for i in [inputs.count - 2, inputs.count - 1] {
            _ = try sample(reader, inputs[i], i+1, old[inputs[i].id]!, early: i % 2 == 1, first: true)
        }
        for base in stride(from: 0, to: n, by: 10) {
            let earlyFirst = (base / 10) % 2 == 1
            for early in [earlyFirst, !earlyFirst] {
                for i in base..<min(n, base+10) {
                    let x = inputs[i]
                    let row = try sample(reader, x, i+1, old[x.id]!, early: early, first: early == earlyFirst)
                    rows.append(row)
                    if smoke { print(group, i+1, early, Int(row.ms), Int(row.search), row.outsideKept, row.sameTop) }
                }
            }
            if rows.count % 100 == 0 || rows.count == 2*n { print(group, rows.count/2, "/", n, "完了") }
        }
        try JSONEncoder().encode(rows).write(to: url, options: .withoutOverwriting)
    }
}

setvbuf(stdout, nil, _IOLBF, 0)
let args = CommandLine.arguments
let model = URL(fileURLWithPath: "../Model")
#if JOINT_TEST
let processor = LanguageModel.Processor.cpu(threads: 2)
#else
let processor = LanguageModel.Processor.gpu(batch: 64, compact: false)
#endif
let reader = try SentenceReader(weights: model.appendingPathComponent("reader.bin"),
                                vocabulary: model.appendingPathComponent("vocab.bin"),
                                model: model.appendingPathComponent("model.gguf"),
                                lexicon: model.appendingPathComponent("lexicon.bin"),
                                processor: processor)
#if JOINT_TEST
testJointSearch(reader)
#else
let folder = URL(fileURLWithPath: args[1], isDirectory: true)
try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
#if JOINT_AUDIT
try audit(reader, folder: folder)
#else
try compare(reader, folder, args.contains("--smoke"))
#endif
#endif
