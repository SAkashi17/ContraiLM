import Foundation

/// 打ったかな → 漢字かな交じりの文の候補。なぞりの読み取りと同じモデルに、もとの zenz の頼み方（かな → 文）で頼む。
extension SentenceReader {
    /// kana：ひらがなかカタカナ。返すのは、点数の高い順に count 個まで。isCancelled が true を返したら、途中でやめる。
    func convert(_ kana: String, count: Int = 8, isCancelled: () -> Bool = { false }) throws -> [String] {
        struct Branch { var bytes: [UInt8] = []; var token: Int32 = 0; var score = 0.0; var parent = 0 }
        let question = tokens(of: "\u{EE00}" + (kana.applyingTransform(.hiraganaToKatakana, reverse: false) ?? kana) + "\u{EE01}")
        var next = [try model.start(with: question)]
        var live = [Branch()], branches = [LanguageModel.trunk], done: [Branch] = []
        defer { model.remove(branches) }
        for step in 0..<Settings.standard.maxTokens {
            if isCancelled() { throw Failure.cancelled }
            var found: [Branch] = []
            for (i, b) in live.enumerated() {
                for (token, value) in top(count, of: next[i], after: [], start: []) {
                    found.append(Branch(bytes: token == weights.eos ? b.bytes : b.bytes + vocabulary[Int(token)], token: token, score: b.score + Double(value), parent: i))
                }
            }
            let kept = found.sorted { $0.score > $1.score }.prefix(count)
            done = Array((done + kept.filter { $0.token == weights.eos }).sorted { $0.score > $1.score }.prefix(count))
            live = kept.filter { $0.token != weights.eos }
            // 点数は書き進めるほど下がるので、残りが届かなくなったら終わり
            if live.isEmpty || (done.count == count && live[0].score < done[count - 1].score) { break }
            let forked = model.copy(live.map { branches[$0.parent] })
            model.remove(branches)
            branches = forked
            do {
                next = try model.extend(live.map(\.token), branches: branches, position: Int32(question.count + step))
            } catch LanguageModel.Failure.outOfMemory {
                break
            }
        }
        var seen = Set<String>()
        return done.map { b in
            let text = String(decoding: b.bytes, as: UTF8.self)
            return "。、".contains(text.last ?? " ") ? String(text.dropLast()) : text          // 打っていない句読点を足すことがある
        }.filter { !$0.isEmpty && seen.insert($0).inserted }
    }

    /// モデルの文字の番号。表にない文字は、バイトごとに分ける。
    private func tokens(of text: String) -> [Int32] {
        text.unicodeScalars.flatMap { c -> [Int32] in
            let bytes = Array(String(c).utf8)
            return numbers[bytes].map { [$0] } ?? bytes.compactMap { numbers[[$0]] }
        }
    }
}
