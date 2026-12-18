// 開発用の合成 200 文で、設定ごとの正解数と時間を測る。 ./tune <重みのフォルダ> <gguf の名前> <dev.json> <幅> [スレッド]
import Foundation
let envAlpha = ProcessInfo.processInfo.environment["ALPHA"].flatMap(Double.init)
struct Item: Decodable { let reading: String; let feats: [[Float]] }
let a = CommandLine.arguments, dir = URL(fileURLWithPath: a[1]), items = try JSONDecoder().decode([Item].self, from: Data(contentsOf: URL(fileURLWithPath: a[3])))
var settings = a[4] == "draft" ? SentenceReader.Settings.draft : .standard
let v = a[4].split(separator: ",").compactMap { Double($0) }       // 幅,margin,読みの数,文の幅
if v.count > 0 { settings.beams = Int(v[0]) }; if v.count > 1 { settings.margin = v[1] }; if v.count > 2 { settings.readings = Int(v[2]) }; if v.count > 3 { settings.surfaceBeams = Int(v[3]) }
if let envAlpha { settings.alpha = envAlpha }
if let v = ProcessInfo.processInfo.environment["COST"] { settings.unknownWordCost = Double(v)! }; if let v = ProcessInfo.processInfo.environment["BONUS"] { settings.bonusWeight = Double(v)! }
let r = try SentenceReader(weights: dir.appendingPathComponent("reader.bin"), vocabulary: dir.appendingPathComponent("vocab.bin"), model: dir.appendingPathComponent(a[2] + ".gguf"), lexicon: ProcessInfo.processInfo.environment["NOLEX"] == nil ? URL(fileURLWithPath: "../Model/lexicon.bin") : nil, largest: settings, memory: 512, processor: a.count > 5 && a[5] == "gpu" ? .gpu(batch: 64, compact: false) : .cpu(threads: a.count > 5 ? Int32(a[5])! : 4))
var hit = 0, joint = 0, marks = ""; var t: [Double] = []
let kata = { (s: String) in s.applyingTransform(.hiraganaToKatakana, reverse: false)! }
for i in items { let s = Date(); let c = try r.read(features: i.feats, settings: settings); t.append(Date().timeIntervalSince(s)); let k = kata(i.reading); hit += c.first?.reading == k ? 1 : 0; let right = c.max { $0.totalScore < $1.totalScore }?.reading == k; joint += right ? 1 : 0; marks += right ? "1" : "0" }
if let out = ProcessInfo.processInfo.environment["OUT"] { try marks.write(toFile: out, atomically: true, encoding: .utf8) }
t.sort(); print("\(a[2]) 幅 \(a[4])：読みの点 \(hit)、読み＋文の点 \(joint)／\(items.count)、平均 \(String(format: "%.2f", t.reduce(0, +) / Double(t.count))) 秒、中央値 \(String(format: "%.2f", t[t.count / 2])) 秒")
