/// かな → 打つローマ字。`nazori/common/kana_romaji.py` と、`decode.py` の safe_prefix を書き直したもの。
/// 綴りは ASCII のバイトの並びで扱う。
struct Romaji {
    enum Style: CaseIterable { case hepburn, kunrei }

    /// 「ん」の n を、いくつなぞるか。konnnichiha（きっちり）、konnichiha（1 つ減らす）、konichiha（次のな行とまとめる）。
    enum Nasal: CaseIterable { case strict, single, merged }

    typealias Spelling = [UInt8]

    // 音節の並びの中の、っ・ん・ー の印（次の音節が決まるまで、綴りが決まらない）
    private static let small: Spelling = [1], nasal: Spelling = [2], long: Spelling = [3]

    /// かな全体の綴り。直せない文字があれば nil。
    static func full(_ kana: String, _ style: Style, _ n: Nasal = .strict) -> Spelling? {
        syllables(kana, style).map { join($0[...], next: [], n) }
    }

    /// 次の文字を採点する前の上界用。末尾の音節が小書きかなと結びつくと、
    /// その直前の「っ」「ん」の綴りまで変わりうるので、そこも含めて保留する。
    static func fixedPart(_ kana: String, _ style: Style, _ n: Nasal) -> Spelling? {
        guard let parts = syllables(kana, style) else { return nil }
        let head = parts.dropLast()
        if let last = head.last, last == small || last == nasal {
            return join(head.dropLast(), next: last, n)
        }
        return join(head, next: [], n)
    }

    /// かなの出だし → この先に何が続いても変わらない、綴りの出だし（キ → キャ のように、最後のかなの後ろは変わりうる）。
    static func safePrefix(_ kana: String, _ style: Style, _ n: Nasal = .strict) -> Spelling? {
        guard let s = syllables(kana, style) else { return nil }
        guard let last = s.last else { return [] }
        switch last {
        case long: return join(s[...], next: [], n)
        case small: return join(s.dropLast(), next: small, n)
        case nasal: return join(s.dropLast(), next: nasal, n) + ascii("n")                    // n か nn かは次で決まる。n までは確か
        case ascii("u"), ascii("i"), ascii("hu"): return join(s.dropLast(), next: last, n)     // ウィ・イェ・ファ などで最初の文字が変わりうる
        default: return join(s.dropLast(), next: last, n) + [last[0]]
        }
    }

    private static func join(_ s: ArraySlice<Spelling>, next tail: Spelling, _ n: Nasal) -> Spelling {
        var out: Spelling = []
        for i in s.indices {
            let next = i + 1 < s.endIndex ? s[i + 1] : tail
            let isPlain = !next.isEmpty && next != small && next != nasal && next != long
            switch s[i] {
            case long: out.append(UInt8(ascii: "-"))
            case small: if isPlain, !isVowel(next[0]) { out.append(next[0]) } else { out += ascii("xtu") }      // 次の子音を重ねる
            case nasal:
                let single = isPlain && !isVowel(next[0]) && next[0] != UInt8(ascii: "y") && next[0] != UInt8(ascii: "n")
                switch n {
                case .strict: out += ascii(single ? "n" : "nn")
                case .single: out += ascii("n")
                case .merged: if !(isPlain && next[0] == UInt8(ascii: "n")) { out += ascii("n") }
                }
            default: out += s[i]
            }
        }
        return out
    }

    private static func syllables(_ kana: String, _ style: Style) -> [Spelling]? {
        let c = kana.unicodeScalars.map(hiragana)
        let table = style == .kunrei ? kunrei : hepburn
        var out: [Spelling] = []
        var i = 0
        while i < c.count {
            if let mark = marks[c[i]] {
                out.append(mark)
                i += 1
            } else if i + 1 < c.count, let s = table.pairs[c[i] << 16 | c[i + 1]] {
                out.append(s)
                i += 2
            } else if let s = table.singles[c[i]] {
                out.append(s)
                i += 1
            } else {
                return nil
            }
        }
        return out
    }

    /// カタカナをひらがなに（ー はそのまま。ヵ・ヶ は か・け）。
    private static func hiragana(_ c: Unicode.Scalar) -> UInt32 {
        switch c.value {
        case 0x30A1...0x30F4: c.value - 0x60
        case 0x30F5: 0x304B
        case 0x30F6: 0x3051
        default: c.value
        }
    }

    private static func ascii(_ s: String) -> Spelling { Array(s.utf8) }
    private static func isVowel(_ c: UInt8) -> Bool { vowels.contains(c) }
    private static let vowels = Set("aiueo".utf8)
    private static let marks: [UInt32: Spelling] = [0x3063: small, 0x3093: nasal, 0x30FC: long]

    // MARK: 綴りの表

    private struct Table {
        var singles: [UInt32: Spelling] = [:]
        var pairs: [UInt32: Spelling] = [:]

        init(_ singles: String, _ pairs: String, yoon: String) {
            for (k, v) in Self.entries(singles) { self.singles[k[0]] = v }
            for (k, v) in Self.entries(yoon) {
                for (y, vowel) in [("ゃ", "a"), ("ゅ", "u"), ("ょ", "o")] { self.pairs[k[0] << 16 | y.unicodeScalars.first!.value] = v + ascii(vowel) }
            }
            for (k, v) in Self.entries(pairs) { self.pairs[k[0] << 16 | k[1]] = v }           // 拗音より先に見る組
        }

        /// 後の方の表が、前の表の同じかなを置き換える。
        private static func entries(_ s: String) -> [([UInt32], Spelling)] {
            let w = s.split(whereSeparator: \.isWhitespace)
            return stride(from: 0, to: w.count, by: 2).map { (w[$0].unicodeScalars.map(\.value), ascii(String(w[$0 + 1]))) }
        }
    }

    private static let base = """
        あ a い i う u え e お o か ka き ki く ku け ke こ ko さ sa し shi す su せ se そ so た ta ち chi つ tsu て te と to
        な na に ni ぬ nu ね ne の no は ha ひ hi ふ fu へ he ほ ho ま ma み mi む mu め me も mo や ya ゆ yu よ yo
        ら ra り ri る ru れ re ろ ro わ wa を wo ゐ wi ゑ we が ga ぎ gi ぐ gu げ ge ご go ざ za じ ji ず zu ぜ ze ぞ zo
        だ da ぢ di づ du で de ど do ば ba び bi ぶ bu べ be ぼ bo ぱ pa ぴ pi ぷ pu ぺ pe ぽ po ゔ vu
        ぁ xa ぃ xi ぅ xu ぇ xe ぉ xo ゃ xya ゅ xyu ょ xyo ゎ xwa ゕ xka ゖ xke
        """
    private static let combos = """
        しぇ she じぇ je ちぇ che てぃ thi でぃ dhi でゅ dhu とぅ twu どぅ dwu ふぁ fa ふぃ fi ふぇ fe ふぉ fo ふゅ fyu うぃ wi うぇ we うぉ who
        ゔぁ va ゔぃ vi ゔぇ ve ゔぉ vo つぁ tsa つぃ tsi つぇ tse つぉ tso いぇ ye くぁ kwa ぐぁ gwa
        """
    private static let yoon = "き ky ぎ gy に ny ひ hy び by ぴ py み my り ry ぢ dy"
    private static let hepburn = Table(base, combos, yoon: yoon + " し sh ち ch じ j")
    private static let kunrei = Table(base + " し si ち ti つ tu ふ hu じ zi", combos + " しぇ sye じぇ zye ちぇ tye", yoon: yoon + " し sy ち ty じ zy")
}
