import Foundation

/// 1 文字ずつ消したあとに、残した文に合わせて、読みと線を切る。
enum Trimming {
    /// 文（surface）とその読み（reading、カタカナ）のうち、残した文（kept。surface の出だし）に当たる読み。決められなければ nil。
    static func reading(of kept: String, in surface: String, reading: String) -> String? {
        guard !kept.isEmpty, surface.hasPrefix(kept) else { return nil }
        if kept == surface { return reading }
        let kana = Array(reading), rest = String(surface.dropFirst(kept.count))
        let head = guess(kept), tail = guess(rest)
        // かなの所がぴったり合う切り方の中から、辞書の読みにいちばん近いものを選ぶ
        let splits = (1...max(kana.count, 1)).filter { $0 <= kana.count && matches(kept, kana[..<$0]) && matches(rest, kana[$0...]) }
        return splits.min { cost($0) < cost($1) }.map { String(kana[..<$0]) }

        func cost(_ n: Int) -> Int { distance(head, Array(kana[..<n])) + distance(tail, Array(kana[n...])) }
    }

    /// 文のかなの所は読みと同じ、漢字などの所は 1 文字以上の読み、として合うか。
    private static func matches(_ text: String, _ kana: ArraySlice<Character>) -> Bool {
        let text = Array(katakana(text)), kana = Array(kana)
        // reach：読みを何文字使った所まで来られるか
        var reach: Set<Int> = [0]
        var wasWild = false
        for c in text {
            if isKana(c) {
                reach = Set(reach.filter { $0 < kana.count && kana[$0] == c }.map { $0 + 1 })
                wasWild = false
            } else {
                // 漢字 1 つは 1 文字以上。続く漢字は、まとめて 1 文字以上（「今日」のように、1 字ずつに分けられない読みがある）
                let least = reach.min() ?? kana.count
                reach = Set(wasWild ? reach : Set(least + 1 <= kana.count ? Array(least + 1...kana.count) : []))
                wasWild = true
            }
            if reach.isEmpty { return false }
        }
        return reach.contains(kana.count)
    }

    /// OS の辞書で付けた読み（だいたい合っていればよい）。
    private static func guess(_ text: String) -> [Character] {
        let all = CFRange(location: 0, length: CFStringGetLength(text as CFString))
        guard let t = CFStringTokenizerCreate(nil, text as CFString, all, kCFStringTokenizerUnitWord, Locale(identifier: "ja") as CFLocale) else { return Array(katakana(text)) }
        var out = ""
        while !CFStringTokenizerAdvanceToNextToken(t).isEmpty {
            let r = CFStringTokenizerGetCurrentTokenRange(t)
            let word = (text as NSString).substring(with: NSRange(location: r.location, length: r.length))
            if katakana(word).allSatisfy(isKana) {
                out += katakana(word)
            } else if let latin = CFStringTokenizerCopyCurrentTokenAttribute(t, kCFStringTokenizerAttributeLatinTranscription) as? String {
                out += latin.applyingTransform(.latinToKatakana, reverse: false) ?? word
            }
        }
        return Array(out)
    }

    private static func katakana(_ s: String) -> String { s.applyingTransform(.hiraganaToKatakana, reverse: false) ?? s }
    private static func isKana(_ c: Character) -> Bool { c == "ー" || ("ァ"..."ヶ").contains(c) }

    private static func distance(_ a: [Character], _ b: [Character]) -> Int {
        var d = Array(0...b.count)
        for (i, x) in a.enumerated() {
            var left = d[0]
            d[0] = i + 1
            for (j, y) in b.enumerated() {
                let next = min(d[j + 1] + 1, d[j] + 1, left + (x == y ? 0 : 1))
                left = d[j + 1]
                d[j + 1] = next
            }
        }
        return d[b.count]
    }

    /// 読み（reading）の途中（kept まで）で、線を切る。encoded は、その線を読み取り部で読んだ結果。
    /// 文字と時刻の対応は、CTC でいちばんありそうな並べ方から決める。
    static func strokes(_ strokes: [[[Double]]], encoded: [GestureEncoder.Output], reading: String, kept: String) -> [[[Double]]]? {
        if kept == reading { return strokes }
        let v = GestureEncoder.classes
        let logProbs = encoded.flatMap(\.logProbs)
        let frames = logProbs.count / v
        var best: (score: Float, last: Int, first: Int)?                  // 残す最後の文字が終わるフレームと、次の文字が始まるフレーム
        for style in Romaji.Style.allCases {
            guard let all = Romaji.full(reading, style), let head = Romaji.full(kept, style) else { continue }
            let n = zip(all, head).prefix { $0 == $1 }.count              // 「ん」などは、次の文字で綴りが変わるので、同じ所まで
            guard n > 0, n < all.count, let a = align(all, logProbs: logProbs, frames: frames) else { continue }
            if best == nil || a.score > best!.score { best = (a.score, a.spans[n - 1].upperBound, a.spans[n].lowerBound) }
        }
        guard let best else { return nil }
        let cut = best.last + (best.first - best.last) / 2
        var start = 0
        for (k, e) in encoded.enumerated() {
            let count = e.logProbs.count / v
            if cut < start + count {
                let until = Features.time(ofRow: 2 * (cut - start), in: strokes[k])
                let points = strokes[k].filter { $0[2] - strokes[k][0][2] <= until }
                return Array(strokes[..<k]) + (points.count > 1 ? [points] : [])
            }
            start += count
        }
        return strokes
    }

    /// 綴りの文字ごとに、どのフレームで出たか（いちばんありそうな並べ方）。
    private static func align(_ spelling: Romaji.Spelling, logProbs: [Float], frames: Int) -> (score: Float, spans: [ClosedRange<Int>])? {
        let v = GestureEncoder.classes
        let symbols = spelling.map { $0 == UInt8(ascii: "-") ? 27 : Int($0 - UInt8(ascii: "a")) + 1 }
        let states = [0] + symbols.flatMap { [$0, 0] }                    // 空白・文字・空白・文字・…・空白
        var score = [Float](repeating: -.infinity, count: states.count)
        score[0] = logProbs[0]
        score[1] = logProbs[states[1]]
        var from = [[Int8]](repeating: [Int8](repeating: 0, count: states.count), count: frames)       // いくつ前の状態から来たか
        for t in 1..<max(frames, 1) {
            var next = score
            for s in states.indices {
                var (top, step) = (score[s], 0)
                if s > 0, score[s - 1] > top { (top, step) = (score[s - 1], 1) }
                if s > 1, states[s] != 0, states[s] != states[s - 2], score[s - 2] > top { (top, step) = (score[s - 2], 2) }
                next[s] = top + logProbs[t * v + states[s]]
                from[t][s] = Int8(step)
            }
            score = next
        }
        var s = score[states.count - 1] >= score[states.count - 2] ? states.count - 1 : states.count - 2
        guard score[s].isFinite else { return nil }
        let total = score[s]
        var spans = [ClosedRange<Int>?](repeating: nil, count: symbols.count)
        for t in stride(from: frames - 1, through: 0, by: -1) {
            if s % 2 == 1 { spans[s / 2] = t...(spans[s / 2]?.upperBound ?? t) }
            s -= Int(from[t][s])
        }
        let found = spans.compactMap { $0 }
        return found.count == symbols.count ? (total, found) : nil
    }
}
