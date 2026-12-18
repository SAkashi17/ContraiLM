// Python の答え（golden_*.json）と、Swift の答えを比べる。 ./check <重みのフォルダ> <gguf の名前> <golden.json> [幅] [記憶]
import Foundation
let envAlpha = ProcessInfo.processInfo.environment["ALPHA"].flatMap(Double.init)

struct Golden: Decodable {
    struct Cand: Decodable { let reading, surface: String; let total, joint: Double
        init(from d: Decoder) throws { var c = try d.unkeyedContainer(); reading = try c.decode(String.self); surface = try c.decode(String.self); total = try c.decode(Double.self); joint = try c.decode(Double.self) } }
    let id, reading: String; let strokes: [[[Double]]]; let frames: [Int]; let feat_sum: [Double]; let feat0, lp0, prefix: [Float]; let prefix_len: Int; let cands: [Cand]
}
let a = CommandLine.arguments, dir = URL(fileURLWithPath: a[1]); setvbuf(stdout, nil, _IOLBF, 0)
let gold = try JSONDecoder().decode([Golden].self, from: Data(contentsOf: URL(fileURLWithPath: a[3])))
var settings = SentenceReader.Settings.standard; if a.count > 4 { settings.beams = Int(a[4])! }; if let m = ProcessInfo.processInfo.environment["MARGIN"] { settings.margin = Double(m)! }; if let n = ProcessInfo.processInfo.environment["READINGS"] { settings.readings = Int(n)! }
if let envAlpha { settings.alpha = envAlpha }
if let v = ProcessInfo.processInfo.environment["COST"] { settings.unknownWordCost = Double(v)! }; if let v = ProcessInfo.processInfo.environment["BONUS"] { settings.bonusWeight = Double(v)! }
let reader = try SentenceReader(weights: dir.appendingPathComponent("reader.bin"), vocabulary: dir.appendingPathComponent("vocab.bin"), model: dir.appendingPathComponent(a[2] + ".gguf"), lexicon: ProcessInfo.processInfo.environment["NOLEX"] == nil ? URL(fileURLWithPath: "../Model/lexicon.bin") : nil, largest: settings, memory: a.count > 5 ? Int(a[5])! : 512, processor: ProcessInfo.processInfo.environment["GPU"] != nil ? .gpu(batch: 64, compact: ProcessInfo.processInfo.environment["GPU"] == "8") : .cpu(threads: 4))
func footprint() -> Double { var i = task_vm_info_data_t(), n = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<integer_t>.size); _ = withUnsafeMutablePointer(to: &i) { $0.withMemoryRebound(to: integer_t.self, capacity: Int(n)) { task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &n) } }; return Double(i.phys_footprint) / 1048576 }
let loaded = footprint(); var most = 0.0, failed = 0
let w = try Weights(contentsOf: dir.appendingPathComponent("reader.bin")), enc = GestureEncoder(weights: w)
func gap(_ x: [Float], _ y: [Float]) -> Float { x.count == y.count ? zip(x, y).map { abs($0 - $1) }.max() ?? 0 : .infinity }
var saved: [[String: Any]] = []
var feat: Float = 0, lp: Float = 0, pre: Float = 0, frames = 0, length = 0, same = 0, all = 0, hit = 0, joint = 0, inside = 0, score = 0.0; var times: [Double] = []
for g in gold {
    let f = g.strokes.map { Features.make($0, keys: w["keys"].values) }; frames += f.map { $0.count / 32 } == g.frames ? 1 : 0
    let e = enc(f); if !g.feat0.isEmpty { feat = max(feat, gap(f[0], g.feat0)); lp = max(lp, gap(e[0].logProbs, g.lp0)) }
    let p = reader.prefix(e); length += p.count / 768 == g.prefix_len ? 1 : 0; if !g.prefix.isEmpty { pre = max(pre, gap(p, g.prefix)) }
    let t = Date(); var c: [SentenceReader.Candidate] = []; do { c = try reader.read(g.strokes, settings: settings) } catch { failed += 1; print("  失敗 \(g.id) \(error)") }; times.append(Date().timeIntervalSince(t)); most = max(most, footprint())
    let byReading = c.sorted { $0.readingScore > $1.readingScore }; let s1 = byReading.first.map { $0.reading == g.cands[0].reading && $0.surface == g.cands[0].surface } ?? false; same += s1 ? 1 : 0; all += byReading.map(\.reading) == g.cands.map(\.reading) && byReading.map(\.surface) == g.cands.map(\.surface) ? 1 : 0
    if s1 { score = max(score, abs(byReading[0].readingScore - g.cands[0].total)) } else { print("  ちがう \(g.id)：\(byReading.first?.reading ?? "なし") ／ 見本 \(g.cands[0].reading)") }
    saved.append(["id": g.id, "sec": times.last!, "cands": c.map { [$0.reading, $0.surface] }, "points": c.map(\.totalScore)])
    let k = g.reading.applyingTransform(.hiraganaToKatakana, reverse: false)!; hit += byReading.first?.reading == k ? 1 : 0; joint += c.first?.reading == k ? 1 : 0; inside += c.contains { $0.reading == k } ? 1 : 0
}
times.sort(); print("文 \(gold.count)：フレーム数が同じ \(frames)、列の長さが同じ \(length)、1 位が同じ \(same)、候補が全部同じ \(all) ｜ ずれの最大：特徴 \(feat)、対数確率 \(lp)、LLM に入れる列 \(pre)、1 位の点 \(String(format: "%.3f", score))")
print("正解と同じ読み：読みの点 \(hit)、読み＋文の点 \(joint)、候補の中 \(inside) ｜ 1 文 中央値 \(String(format: "%.2f", times[times.count / 2])) 秒、最大 \(String(format: "%.2f", times.last!)) 秒")
print("メモリ：読み込み後 \(String(format: "%.1f", loaded)) MB、読んでいる間の最大 \(String(format: "%.1f", most)) MB（見本の \(a[3]) の分を含む）、失敗 \(failed)")
if let out = ProcessInfo.processInfo.environment["OUT"] { try JSONSerialization.data(withJSONObject: saved).write(to: URL(fileURLWithPath: out)) }
