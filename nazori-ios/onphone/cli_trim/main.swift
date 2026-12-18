// 1 文字ずつ消したあとに、続きをなぞり直す場面の確かめ。 ./trim <重みのフォルダ> <gguf> <golden.json> <消す文字数の最大>
// 読めた文の後ろを k 文字消し、消した所の線だけを、もう一度なぞった線として足して読む。「手がかりあり」は残した文と線を使い、「なし」は足した線だけを読む。
import Foundation
struct Golden: Decodable { let id, reading: String; let strokes: [[[Double]]] }
let a = CommandLine.arguments, dir = URL(fileURLWithPath: a[1]); setvbuf(stdout, nil, _IOLBF, 0)
let gold = try JSONDecoder().decode([Golden].self, from: Data(contentsOf: URL(fileURLWithPath: a[3])))
let r = try SentenceReader(weights: dir.appendingPathComponent("reader.bin"), vocabulary: dir.appendingPathComponent("vocab.bin"), model: dir.appendingPathComponent(a[2] + ".gguf"), lexicon: URL(fileURLWithPath: "../Model/lexicon.bin"), processor: .cpu(threads: 2))
var rng = SystemRandomNumberGenerator(); srand48(7); var n = 0, fail = 0, with = 0, without = 0, kept = 0, start = 0, time: [Double] = []; let kata = { (s: String) in s.applyingTransform(.hiraganaToKatakana, reverse: false)! }
for g in gold {
    let k = kata(g.reading); guard let c = try r.read(g.strokes).first, c.reading == k, c.surface.count > 3 else { continue }
    let drop = 1 + Int(drand48() * Double(min(Int(a[4])!, c.surface.count - 2))), keep = String(c.surface.dropLast(drop)); n += 1
    let t = Date(); guard let (cut, head) = r.trim(g.strokes, reading: c.reading, surface: c.surface, keeping: keep) else { fail += 1; print("  切れない：\(c.surface) → \(keep)"); continue }; time.append(Date().timeIntervalSince(t))
    // 消した所の線：切った線の終わりから先
    var rest: [[[Double]]] = []; for (i, s) in g.strokes.enumerated() { if i < cut.count - 1 { continue }; let from = i == cut.count - 1 ? cut[i].count - 1 : 0; let p = Array(s[from...]); if p.count > 2 { rest.append(p.map { [$0[0], $0[1], $0[2] - p[0][2]] }) } }
    let x = try r.read(features: (cut + rest).map(r.features), keeping: head).first; let y = try r.read(rest).first
    kept += x?.surface.hasPrefix(keep) == true ? 1 : 0; with += x?.reading == k ? 1 : 0; without += head.reading + (y?.reading ?? "") == k ? 1 : 0; start += k.hasPrefix(head.reading) ? 1 : 0
    if n <= 12 || x?.reading != k { print("  \(c.surface) → \(keep)［\(head.reading)］→ 手がかりあり \(x?.surface ?? "なし")、なし \(y?.surface ?? "なし")") }
}
time.sort(); print("文 \(n)：切れなかった \(fail)、残した文がそのまま \(kept) ｜ 続きまで読みが合った：手がかりあり \(with)、なし \(without) ｜ 切るのにかかった時間 中央値 \(String(format: "%.3f", time[time.count / 2])) 秒")
