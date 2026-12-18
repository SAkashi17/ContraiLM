import Foundation

/// よく使う言葉の辞書（onphone/lexicon.py が作る lexicon.bin）。短い入力で、線に合う言葉を探すのに使う。
/// ファイルのまま読むので、メモリの上限にはほとんど数えられない。
final class Lexicon {
    struct Word: Equatable {
        /// 読み（カタカナ）と文。
        let reading, surface: String
        /// 線との合い具合（CTC の点）と、よく使う言葉ほど大きい、足す点。
        let fit, bonus: Double
    }

    private let data: NSData
    private let spellingCount, wordCount: Int
    private let spellingStarts, spellingWords, wordStarts: UnsafePointer<UInt32>
    private let bonuses: UnsafePointer<Float>
    private let spellings, words: UnsafePointer<UInt8>

    init(contentsOf url: URL) throws {
        data = try NSData(contentsOf: url, options: .alwaysMapped)
        let head = data.bytes.assumingMemoryBound(to: UInt32.self)
        spellingCount = Int(head[0])
        wordCount = Int(head[1])
        spellingStarts = head + 2
        spellingWords = spellingStarts + spellingCount + 1
        wordStarts = spellingWords + spellingCount
        bonuses = UnsafeRawPointer(wordStarts + wordCount + 1).assumingMemoryBound(to: Float.self)
        spellings = UnsafeRawPointer(bonuses + wordCount).assumingMemoryBound(to: UInt8.self)
        words = spellings + Int(spellingStarts[spellingCount])
    }

    /// 線にいちばん合う言葉を、合う順に count 個まで。margin：いちばん合う言葉より、これより悪いものは出さない。
    /// 綴りの出だしの点は、その先のどの綴りの点より必ず高いので、点の高い出だしから順にのばせば、見落とさない。
    func search(_ guide: CTCGuide, count: Int = 12, margin: Double = 12, limit: Int = 4000) -> [Word] {
        struct Branch { let range: Range<Int>; let spelling: Romaji.Spelling; let score: Double }
        var open = [Branch(range: 0..<spellingCount, spelling: [], score: 0)]            // score の小さい順
        var found: [Int: Double] = [:]                                                   // 言葉の番号 → いちばん良い点
        var best = -Double.infinity
        for _ in 0..<limit {
            guard let b = open.popLast(), b.score >= best - margin else { break }
            let depth = b.spelling.count
            var i = b.range.lowerBound
            if length(i) == depth {                  // ここで終わる綴り
                let score = guide.fullScore(b.spelling)
                best = max(best, score)
                while i < b.range.upperBound, length(i) == depth {
                    let word = Int(spellingWords[i])
                    found[word] = max(found[word] ?? -.infinity, score)
                    i += 1
                }
            }
            while i < b.range.upperBound {
                let letter = spellings[Int(spellingStarts[i]) + depth]
                let end = firstIndex(in: i..<b.range.upperBound, depth: depth) { $0 > letter }
                let next = b.spelling + [letter]
                let score = guide.prefixScore(next)
                if score >= best - margin {
                    var (low, high) = (0, open.count)
                    while low < high {
                        let mid = (low + high) / 2
                        if open[mid].score < score { low = mid + 1 } else { high = mid }
                    }
                    open.insert(Branch(range: i..<end, spelling: next, score: score), at: low)
                }
                i = end
            }
        }
        return found.filter { $0.value >= best - margin }.sorted { ($0.value, $1.key) > ($1.value, $0.key) }.prefix(count).map { index, fit in
            let text = String(decoding: UnsafeBufferPointer(start: words + Int(wordStarts[index]), count: Int(wordStarts[index + 1] - wordStarts[index])), as: UTF8.self)
            let parts = text.split(separator: "\t", maxSplits: 1).map(String.init)
            return Word(reading: parts[0].applyingTransform(.hiraganaToKatakana, reverse: false) ?? parts[0], surface: parts[1], fit: fit, bonus: Double(bonuses[index]))
        }

        func length(_ i: Int) -> Int { Int(spellingStarts[i + 1] - spellingStarts[i]) }
    }

    /// range の中で、depth 番目の文字が条件に合う最初の綴り（綴りは辞書順に並んでいる）。
    private func firstIndex(in range: Range<Int>, depth: Int, where isPast: (UInt8) -> Bool) -> Int {
        var (low, high) = (range.lowerBound, range.upperBound)
        while low < high {
            let mid = (low + high) / 2
            if isPast(spellings[Int(spellingStarts[mid]) + depth]) { high = mid } else { low = mid + 1 }
        }
        return low
    }
}
