// 決まった読みに、X と同じ「読みの点」を付ける（言語モデルの点と、線との合い具合を分けて出す）。
//   ./score <重みのフォルダ> <gguf の名前> <golden.json> <読みの一覧.json> <出力.json>
// 読みの一覧：{"文の id": ["カタカナの読み", …]}。出力：{"文の id": [{"reading", "lm", "ctc"}, …]}。
// 言語モデルの点は、読みと区切りの記号までを書く対数確率の和（文字の切り方は、読みに沿う中でモデルがいちばん選ぶもの。SentenceReader.score と同じ）。
import Foundation
struct Golden: Decodable { let id: String; let strokes: [[[Double]]] }
let a = CommandLine.arguments, dir = URL(fileURLWithPath: a[1]); setvbuf(stdout, nil, _IOLBF, 0)
let gold = try JSONDecoder().decode([Golden].self, from: Data(contentsOf: URL(fileURLWithPath: a[3])))
let wanted = try JSONDecoder().decode([String: [String]].self, from: Data(contentsOf: URL(fileURLWithPath: a[4])))
let reader = try SentenceReader(weights: dir.appendingPathComponent("reader.bin"), vocabulary: dir.appendingPathComponent("vocab.bin"), model: dir.appendingPathComponent(a[2] + ".gguf"), lexicon: nil, largest: .standard, memory: 512,
                                processor: ProcessInfo.processInfo.environment["GPU"] != nil ? .gpu(batch: 64, compact: false) : .cpu(threads: 4))
let w = try Weights(contentsOf: dir.appendingPathComponent("reader.bin")), enc = GestureEncoder(weights: w)
let separator: [UInt8] = Array("\u{EE01}".utf8)

func lmScores(_ readings: [String], prefix: [Float]) throws -> [Double] {
    let model = reader.model, goals = readings.map { Array($0.utf8) + separator }
    let length = Int32(prefix.count / GestureEncoder.modelWidth)
    let first = try model.start(with: prefix)
    var written = goals.map { _ in [UInt8]() }, scores = goals.map { _ in 0.0 }, last = goals.map { _ in Int32(0) }
    var next = goals.map { _ in first }, branches = model.copy(goals.map { _ in LanguageModel.trunk })
    defer { model.remove(branches) }
    var active = Array(goals.indices)
    for step in 0..<SentenceReader.Settings.standard.maxTokens {
        var still: [Int] = []
        for (k, i) in active.enumerated() {
            if let (token, value) = reader.top(1, of: next[k], after: written[i], start: goals[i], exactly: true).first {
                written[i] += reader.vocabulary[Int(token)]; scores[i] += Double(value); last[i] = token
                if written[i].count < goals[i].count { still.append(i) }          // 区切りまで書いたら終わり
            } else { scores[i] = -.infinity }
        }
        active = still
        guard !active.isEmpty else { break }
        next = try model.extend(active.map { last[$0] }, branches: active.map { branches[$0] }, position: length + Int32(step))
    }
    for i in goals.indices where written[i].count < goals[i].count { scores[i] = -.infinity }   // 長すぎて書き終えられなかった
    return scores
}

var out: [String: [[String: Any]]] = [:]
for g in gold {
    guard let rs = wanted[g.id], !rs.isEmpty else { continue }
    let e = enc(g.strokes.map { Features.make($0, keys: w["keys"].values) })
    let prefix = reader.prefix(e), guide = CTCGuide(e)
    var lm: [Double] = []
    for chunk in stride(from: 0, to: rs.count, by: 24) { lm += try lmScores(Array(rs[chunk..<min(chunk + 24, rs.count)]), prefix: prefix) }
    out[g.id] = zip(rs, lm).map { r, s in ["reading": r, "lm": s.isFinite ? s : -1e9, "ctc": guide.score(r, isComplete: true)] }
}
try JSONSerialization.data(withJSONObject: out).write(to: URL(fileURLWithPath: a[5]))
print("読みに点を付けた文：\(out.count)")
