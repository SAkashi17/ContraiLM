import Foundation

/// なぞった線 → 文の候補。`nazori/llm/decode2.py` の decode_reading_first（読みを先に決める探し方）を書き直したもの。
/// 計算は 1 つずつ。どのスレッドから呼んでもよいが、同時には呼ばない。
final class SentenceReader {
    /// 答えの、変えない出だし（1 文字ずつ消したあとに残した文と、その読み）。
    struct Kept: Equatable {
        let reading, surface: String
    }

    struct Candidate: Equatable {
        let reading, surface: String
        /// 読みの点（言語モデル＋線との合い具合）と、文の点も足したもの。
        let readingScore, totalScore: Double
    }

    /// 値は、開発用の合成 200 文で選んだもの（onphone/設定の決め方.md）。
    struct Settings {
        var beams = 16                               // 読みを探すときに残す候補の数（12 から 16 に。onphone/設定の決め方.md、2026-12-18）
        var readings = 4                             // 文にする読みの数
        var surfaceBeams = 2
        var alpha = 0.25                             // 線との合い具合の重み
        var margin = 6.0                             // 1 位との点の差がこれより大きい候補は、残す数に余裕があっても落とす
        var maxTokens = 80
        var unknownWordCost = 3.0                    // 短い入力で、辞書にない読みから引く点
        var bonusWeight = 1.0                        // よく使う言葉に足す点の、効かせ方
        var earlyTrajectory = false                  // 実験用。最初の絞り込みも言語モデルと軌跡の合計点で行う
        private(set) var skipLongLexicon = false

        // 最終評価 X と既存の CLI は、長さによらず辞書を使う設定を維持する。
        static let standard = Settings()
        /// なぞっている途中で使う、速い設定。
        static let draft = Settings(beams: 6, readings: 2, surfaceBeams: 1)

        static func keyboard(isDraft: Bool) -> Settings {
            var settings = isDraft ? draft : standard
            settings.skipLongLexicon = true
            return settings
        }

        func shouldSearchLexicon(_ candidates: [Candidate]) -> Bool {
            // lexicon.py の収録上限は 14 かな。辞書を混ぜる前の、表記点も含む 1 位で判定する。
            guard skipLongLexicon, let best = candidates.max(by: { $0.totalScore < $1.totalScore }) else { return true }
            return best.reading.count <= 14
        }
    }

    enum Failure: Error { case cancelled }

    let weights: Weights
    private let encoder: GestureEncoder
    let model: LanguageModel
    let vocabulary: [[UInt8]]
    /// 文字（バイトの並び）→ 番号。
    let numbers: [[UInt8]: Int32]
    private let lexicon: Lexicon?
    /// 開発用の実機比較で、実際に辞書を検索した回を数える。
    private(set) var lastSearchedLexicon = false
    private static let separator: [UInt8] = Array("\u{EE01}".utf8)          // 読みと文の間の記号

    init(weights: URL, vocabulary: URL, model: URL, lexicon: URL? = nil, largest: Settings = .standard, memory: Int = 512, processor: LanguageModel.Processor = .cpu(threads: 4)) throws {
        self.weights = try Weights(contentsOf: weights)
        encoder = GestureEncoder(weights: self.weights)
        self.lexicon = try lexicon.map { try Lexicon(contentsOf: $0) }
        self.model = try LanguageModel(contentsOf: model, memory: memory, branches: Int32(1 + 2 * largest.beams + 2 * largest.readings * (1 + largest.surfaceBeams)), processor: processor)
        let bytes = [UInt8](try Data(contentsOf: vocabulary))
        var table: [[UInt8]] = [], at = 0
        while at < bytes.count {
            let n = Int(bytes[at])
            table.append(Array(bytes[at + 1..<at + 1 + n]))
            at += 1 + n
        }
        self.vocabulary = table
        numbers = Dictionary(table.enumerated().map { ($1, Int32($0)) }, uniquingKeysWith: { a, _ in a })
    }

    /// strokes：線ごとの [x, y, t]（学習の配置）。候補は、読みの点と文の点を足して、高い順。isCancelled が true を返したら、途中でやめる。
    func read(_ strokes: [[[Double]]], settings: Settings = .standard, isCancelled: () -> Bool = { false }) throws -> [Candidate] {
        try read(features: strokes.map(features), settings: settings, isCancelled: isCancelled)
    }

    func features(of points: [[Double]]) -> [Float] { Features.make(points, keys: weights["keys"].values) }

    func read(features: [[Float]], keeping kept: Kept? = nil, settings: Settings = .standard, isCancelled: () -> Bool = { false }) throws -> [Candidate] {
        let encoded = encoder(features)
        if isCancelled() { throw Failure.cancelled }
        let prefix = self.prefix(encoded)
        let length = Int32(prefix.count / GestureEncoder.modelWidth)
        let guide = CTCGuide(encoded)
        let readings = try findReadings(prefix: prefix, length: length, guide: guide, start: Array((kept?.reading ?? "").utf8), settings: settings, isCancelled: isCancelled)
        let surfaces = try findSurfaces(after: readings, length: length, start: Array((kept?.surface ?? "").utf8), settings: settings, isCancelled: isCancelled)
        var found = zip(readings, surfaces).map { r, s in
            Candidate(reading: r.reading, surface: s.text, readingScore: r.total, totalScore: r.total + s.score)
        }
        lastSearchedLexicon = false
        if let lexicon, kept == nil, settings.shouldSearchLexicon(found) {
            lastSearchedLexicon = true
            found = try mix(found, with: lexicon.search(guide), prefix: prefix, settings: settings)
        }
        return found.sorted { $0.totalScore > $1.totalScore }
    }

    /// 短い入力では、モデルが、ふつう使わない言葉を答えることがある。線に合う辞書の言葉もモデルに採点させて、合わせて並べ直す。
    private func mix(_ found: [Candidate], with words: [Lexicon.Word], prefix: [Float], settings: Settings) throws -> [Candidate] {
        guard !words.isEmpty else { return found }
        let bonuses = Dictionary(words.map { ($0.reading, $0.bonus) }, uniquingKeysWith: max)
        let known = Set(found.map(\.reading))
        let new = words.filter { !known.contains($0.reading) }
        let scores = try score(new.map { ($0.reading, $0.surface) }, prefix: prefix)
        return found.map { c in
            let change = bonuses[c.reading].map { $0 * settings.bonusWeight } ?? -settings.unknownWordCost
            return Candidate(reading: c.reading, surface: c.surface, readingScore: c.readingScore + change, totalScore: c.totalScore + change)
        } + zip(new, scores).map { w, s in
            let total = s + settings.alpha * w.fit + w.bonus * settings.bonusWeight
            return Candidate(reading: w.reading, surface: w.surface, readingScore: total, totalScore: total)
        }
    }

    /// 決まった読みと文に、モデルが付ける点。全部をまとめて、1 文字ずつ進める。
    private func score(_ texts: [(reading: String, surface: String)], prefix: [Float]) throws -> [Double] {
        guard !texts.isEmpty else { return [] }
        let goals = texts.map { Array($0.reading.utf8) + Self.separator + Array($0.surface.utf8) }
        let length = Int32(prefix.count / GestureEncoder.modelWidth)
        let first = try model.start(with: prefix)
        var written = goals.map { _ in [UInt8]() }, scores = goals.map { _ in 0.0 }, last = goals.map { _ in Int32(0) }
        var next = goals.map { _ in first }, branches = model.copy(goals.map { _ in LanguageModel.trunk })
        defer { model.remove(branches) }
        var active = Array(goals.indices)
        for step in 0..<Settings.standard.maxTokens {
            var still: [Int] = []
            for (k, i) in active.enumerated() {
                if written[i].count == goals[i].count {          // 書き終えた：終わりの記号の点を足す
                    scores[i] += Double(next[k][Int(weights.eos)])
                } else if let (token, value) = top(1, of: next[k], after: written[i], start: goals[i], exactly: true).first {
                    written[i] += vocabulary[Int(token)]
                    scores[i] += Double(value)
                    last[i] = token
                    still.append(i)
                } else {
                    scores[i] = -.infinity
                }
            }
            active = still
            guard !active.isEmpty else { break }
            next = try model.extend(active.map { last[$0] }, branches: active.map { branches[$0] }, position: length + Int32(step))
        }
        return scores
    }

    /// 読んだ文（surface と reading）の出だし（keeping）だけを残したときの、線と読み。線を切る所が決められなければ nil。
    func trim(_ strokes: [[[Double]]], reading: String, surface: String, keeping: String) -> (strokes: [[[Double]]], kept: Kept)? {
        guard let head = Trimming.reading(of: keeping, in: surface, reading: reading),
              let cut = Trimming.strokes(strokes, encoded: encoder(strokes.map(features)), reading: reading, kept: head) else { return nil }
        return (cut, Kept(reading: head, surface: keeping))
    }

    /// [先頭の記号][線 1][区切り][線 2]…[入力の記号]
    func prefix(_ strokes: [GestureEncoder.Output]) -> [Float] {
        func values(_ name: String) -> [Float] { let t = weights[name]; return Array(UnsafeBufferPointer(start: t.values, count: t.count)) }
        let separator = values("sep")
        return values("lead") + strokes.map(\.embeddings).joined(separator: separator) + values("prompt")
    }

    // MARK: 段 1：読みを探す

    private struct Hypothesis {
        var tokens: [Int32] = []
        var bytes: [UInt8] = []
        var reading = ""
        var score = 0.0                              // 言語モデルの点
        var total = 0.0
        var isComplete = false
        var endsWithoutSeparator = false
        var parent = 0
        /// 書き終えた読みだけ：最後の 1 文字を除いた所までの記憶を持つ枝。文を作るときに、続きから使う。
        var branch: Int32?
    }

    /// 先に採点済みの候補で暫定の下限を作り、残りの全語彙にも軌跡点込みで入れ替わる機会を与える。
    /// 下限に届き得ないものだけ計算を省く。出だしを固定した場合も top と同じ制約を守る。
    private func includeContinuations(_ found: inout [Hypothesis], live: [Hypothesis], next: [[Float]],
                                      start: [UInt8], guide: CTCGuide, settings: Settings) {
        let width = settings.beams
        let seed = Self.best(width, of: found, by: \.total)
        guard seed.count == width, settings.alpha > 0 else { return }
        let floor = seed[width - 1].total
        for (i, h) in live.enumerated() {
            let rest = start.dropFirst(h.bytes.count)
            let limit = settings.alpha * guide.continuationBound(h.reading)
            // top は言語モデル点の降順、同点なら番号順。最後に採点したトークンを境界にする。
            guard let last = found.last(where: { $0.parent == i }) else { continue }
            let boundary = last.endsWithoutSeparator ? weights.eos : last.tokens.last!
            let values = next[i], threshold = values[Int(boundary)]
            if h.score + Double(threshold) + limit < floor { continue }
            for t in values.indices {
                let value = values[t]
                if h.score + Double(value) + limit < floor { continue }
                if value > threshold || (value == threshold && Int32(t) <= boundary) { continue }
                let ends = Int32(t) == weights.eos
                if !rest.isEmpty && (ends || vocabulary[t].isEmpty || !zip(vocabulary[t], rest).allSatisfy(==)) { continue }
                let bytes = ends ? h.bytes : h.bytes + vocabulary[t]
                let (reading, _, separated) = Self.split(bytes)
                let score = h.score + Double(value)
                let total = score + settings.alpha * guide.score(reading, isComplete: separated || ends)
                guard total >= floor else { continue }
                var c = h
                c.parent = i
                c.score = score
                c.total = total
                if !ends { c.tokens.append(Int32(t)) }
                c.bytes = bytes
                c.reading = reading
                c.isComplete = separated || ends
                c.endsWithoutSeparator = ends
                found.append(c)
            }
        }
    }

    private func findReadings(prefix: [Float], length: Int32, guide: CTCGuide, start: [UInt8], settings: Settings, isCancelled: () -> Bool) throws -> [Hypothesis] {
        var live = [Hypothesis()], done: [Hypothesis] = []
        var branches = [LanguageModel.trunk]
        var next = [try model.start(with: prefix)]
        for step in 0..<settings.maxTokens {
            if isCancelled() { throw Failure.cancelled }
            var found: [Hypothesis] = []
            for (i, h) in live.enumerated() {
                for (token, value) in top(settings.beams, of: next[i], after: h.bytes, start: start) {
                    var c = h
                    c.parent = i
                    c.score += Double(value)
                    let ends = token == weights.eos
                    if !ends {
                        c.tokens.append(token)
                        c.bytes += vocabulary[Int(token)]
                    }
                    let (reading, _, isSeparated) = Self.split(c.bytes)
                    c.reading = reading
                    c.isComplete = isSeparated || ends
                    c.endsWithoutSeparator = ends
                    c.total = c.score + settings.alpha * guide.score(reading, isComplete: c.isComplete)
                    found.append(c)
                }
            }
            if settings.earlyTrajectory {
                includeContinuations(&found, live: live, next: next, start: start, guide: guide, settings: settings)
            }
            live = []
            let kept = Self.best(settings.beams, of: found, by: \.total)
            for var c in kept {
                if !c.isComplete {
                    if c.total > kept[0].total - settings.margin { live.append(c) }
                    continue
                }
                let old = done.firstIndex { $0.reading == c.reading }
                if let old, done[old].total >= c.total { continue }
                if !c.endsWithoutSeparator { c.branch = model.copy([branches[c.parent]])[0] }
                if let old { model.remove([done[old].branch].compactMap { $0 }); done[old] = c } else { done.append(c) }
                // 上位に残らないものは、もう戻ってこない
                done = Self.best(done.count, of: done, by: \.total)
                model.remove(done.dropFirst(settings.readings).compactMap(\.branch))
                done = Array(done.prefix(settings.readings))
            }
            // 点数は書き進めるほど下がるので、残りが届かなくなったら終わり
            if live.isEmpty || (done.count >= settings.readings && live[0].total < done[settings.readings - 1].total) { break }
            guide.keepOnly(live.map(\.reading))
            let forked = model.copy(live.map { branches[$0.parent] })
            model.remove(branches)
            branches = forked
            do {
                next = try model.extend(live.map { $0.tokens.last! }, branches: branches, position: length + Int32(step))
            } catch LanguageModel.Failure.outOfMemory {
                break                                // 文が長すぎて、記憶が足りない：ここまでで答える
            }
        }
        model.remove(branches)
        if done.isEmpty {                            // 書き終えた読みがないときは、途中のものを返す
            done = live.prefix(settings.readings).map { var h = $0; h.endsWithoutSeparator = true; return h }
        }
        return done
    }

    // MARK: 段 2：読みに、いちばん点数の高い文を付ける

    /// 1 つの読みから、文を探している途中。
    private struct SurfaceSearch {
        var live: [Hypothesis]
        var done: [Hypothesis] = []
        var branches: [Int32]
        var next: [[Float]] = []
        var isFinished = false
        /// この読みと、変えない出だしをつなげたもの。
        var start: [UInt8] = []

        var best: Hypothesis { done.first ?? live[0] }
    }

    /// 全部の読みを、まとめて 1 文字ずつ進める。
    private func findSurfaces(after readings: [Hypothesis], length: Int32, start: [UInt8], settings: Settings, isCancelled: () -> Bool) throws -> [(text: String, score: Double)] {
        var searches = readings.map { r in
            SurfaceSearch(live: [Hypothesis(tokens: r.tokens, bytes: r.bytes)], branches: [r.branch].compactMap { $0 }, isFinished: r.branch == nil,
                          start: start.isEmpty ? [] : r.bytes + start)
        }
        for _ in 0...settings.maxTokens {
            if isCancelled() { throw Failure.cancelled }
            // 生き残りの、最後の 1 文字を入れる
            let active = searches.indices.filter { !searches[$0].isFinished }
            let moves = active.flatMap { i in searches[i].live.indices.map { (search: i, live: $0) } }
            guard !moves.isEmpty else { break }
            let answers: [[Float]]
            do {
                answers = try model.extend(moves.map { searches[$0.search].live[$0.live].tokens.last! }, branches: moves.map { searches[$0.search].branches[$0.live] },
                                           positions: moves.map { length + Int32(searches[$0.search].live[$0.live].tokens.count) - 1 })
            } catch LanguageModel.Failure.outOfMemory {
                break
            }
            for i in active { searches[i].next = [] }
            for (move, answer) in zip(moves, answers) { searches[move.search].next.append(answer) }
            for i in active { advance(&searches[i], settings: settings) }
        }
        model.remove(searches.flatMap(\.branches))
        return zip(readings, searches).map { r, s in r.branch == nil ? ("", 0) : (Self.split(s.best.bytes).surface, s.best.score) }
    }

    private func advance(_ s: inout SurfaceSearch, settings: Settings) {
        var found: [Hypothesis] = []
        for (i, h) in s.live.enumerated() {
            for (token, value) in top(settings.surfaceBeams, of: s.next[i], after: h.bytes, start: s.start) {
                var c = h
                c.parent = i
                c.score += Double(value)
                c.isComplete = token == weights.eos
                if !c.isComplete {
                    c.tokens.append(token)
                    c.bytes += vocabulary[Int(token)]
                }
                found.append(c)
            }
        }
        let kept = Self.best(settings.surfaceBeams, of: found, by: \.score)
        s.live = kept.filter { !$0.isComplete }
        s.done = Self.best(s.done.count + kept.count, of: s.done + kept.filter(\.isComplete), by: \.score)
        s.isFinished = s.live.isEmpty || (!s.done.isEmpty && s.live[0].score < s.done[0].score)
        let forked = s.isFinished ? [] : model.copy(s.live.map { [branches = s.branches] in branches[$0.parent] })
        model.remove(s.branches)
        s.branches = forked
    }

    // MARK: 道具

    /// 書いた文字 → (読み, 文, 読みを書き終えたか)。書きかけの文字（バイトが足りない）は捨てる。
    private static func split(_ bytes: [UInt8]) -> (reading: String, surface: String, isSeparated: Bool) {
        func text(_ b: ArraySlice<UInt8>, trimmed: Bool) -> String {
            var s = String(decoding: b, as: UTF8.self)
            while trimmed, s.unicodeScalars.last == "\u{FFFD}" { s.unicodeScalars.removeLast() }
            return s
        }
        let n = separator.count
        if bytes.count >= n, let at = (0...bytes.count - n).first(where: { bytes[$0] == separator[0] && bytes[$0 + 1] == separator[1] && bytes[$0 + 2] == separator[2] }) {
            return (text(bytes[..<at], trimmed: false), text(bytes[(at + n)...], trimmed: true), true)
        }
        return (text(bytes[...], trimmed: true), "", false)
    }

    /// 次の文字を、大きい方から n 個（番号と値）。書いた所がまだ start に届いていなければ、start どおりに進む文字だけから選ぶ。
    /// exactly：start を越えて書く文字は選ばない。
    func top(_ n: Int, of p: [Float], after written: [UInt8], start: [UInt8], exactly: Bool = false) -> [(token: Int32, value: Float)] {
        let rest = start.dropFirst(written.count)
        var best: [(token: Int32, value: Float)] = []
        p.withUnsafeBufferPointer { p in
            for i in p.indices where best.count < n || p[i] > best[best.count - 1].value {
                if !rest.isEmpty, vocabulary[i].isEmpty || Int32(i) == weights.eos || !zip(vocabulary[i], rest).allSatisfy(==) || (exactly && vocabulary[i].count > rest.count) { continue }
                var at = best.count
                while at > 0, best[at - 1].value < p[i] { at -= 1 }
                best.insert((Int32(i), p[i]), at: at)
                if best.count > n { best.removeLast() }
            }
        }
        return best
    }

    /// 点数の高い順に n 個。同じ点なら、前にあった方が先。
    private static func best(_ n: Int, of list: [Hypothesis], by score: KeyPath<Hypothesis, Double>) -> [Hypothesis] {
        list.enumerated().sorted { ($1.element[keyPath: score], $0.offset) < ($0.element[keyPath: score], $1.offset) }.prefix(n).map(\.element)
    }
}
