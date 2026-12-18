// かな漢字変換の答え合わせ。 ./kkc <重みのフォルダ> <gguf の名前> <kkc.json（reading・surface・kind・top）>
import Foundation
struct Item: Decodable { let kind, reading, surface: String; let top: [String] }
let a = CommandLine.arguments, dir = URL(fileURLWithPath: a[1]), items = try JSONDecoder().decode([Item].self, from: Data(contentsOf: URL(fileURLWithPath: a[3])))
let r = try SentenceReader(weights: dir.appendingPathComponent("reader.bin"), vocabulary: dir.appendingPathComponent("vocab.bin"), model: dir.appendingPathComponent(a[2] + ".gguf"),
                           processor: ProcessInfo.processInfo.environment["GPU"] == nil ? .cpu(threads: 4) : .gpu(batch: 64, compact: ProcessInfo.processInfo.environment["GPU"] == "8"))
var sum: [String: (n: Int, first: Int, five: Int, same: Int)] = [:], t: [Double] = []
for i in items {
    let s = Date(), c = try r.convert(i.reading); t.append(Date().timeIntervalSince(s))
    var x = sum[i.kind] ?? (0, 0, 0, 0); x.n += 1; x.first += c.first == i.surface ? 1 : 0; x.five += c.contains(i.surface) ? 1 : 0; x.same += c.first == i.top.first ? 1 : 0; sum[i.kind] = x
    if ProcessInfo.processInfo.environment["SHOW"] != nil, c.first != i.top.first { print("  違う", i.kind, i.reading, "→", c.prefix(4), "／", i.top.prefix(2)) }
    if x.n <= 3 { print("  ", i.reading, "→", c, "／ Python", i.top.prefix(2)) }
}
for (k, x) in sum.sorted(by: { $0.key < $1.key }) { print("\(k)：1 位 \(x.first)、5 位まで \(x.five)、Python と 1 位が同じ \(x.same)／\(x.n)") }
t.sort(); print(String(format: "時間 中央値 %.3f 秒、いちばん長い %.3f 秒", t[t.count / 2], t.last!))
for k in ["こんにちは", "もはや", "きょう", "はし", "わたしはがくせいです", "じんこうちのうえんしゅう", "おつかれさまです", "きって", "か"] { print("  ", k, "→", try r.convert(k)) }
