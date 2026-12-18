/// 1 文字ずつ打ったローマ字 → ひらがな。かなになる前の文字は rest に残る（「か」の途中の k など）。
struct RomajiInput: Equatable {
    private(set) var kana = ""
    private(set) var rest = ""

    var isEmpty: Bool { kana.isEmpty && rest.isEmpty }
    /// 入力欄に見せる形。
    var text: String { kana + rest }
    /// 打ち終わったときの形：最後に残った n は「ん」にする。
    var finished: String { rest == "n" ? kana + "ん" : text }

    mutating func type(_ letter: Character) {
        rest.append(contentsOf: letter.lowercased())
        while !rest.isEmpty {
            if let k = Self.table[rest] {
                kana += k
                rest = ""
            } else if Self.beginnings.contains(rest) {
                return                               // この先で、かなになりうる
            } else {
                let first = rest.removeFirst()       // 最初の 1 文字は、ここで決まる
                if first == "n" {
                    kana += "ん"
                } else if first == rest.first && !"aiueo-".contains(first) || first == "t" && rest.first == "c" {
                    kana += "っ"
                } else {
                    kana.append(first)               // かなにならない文字は、そのまま残す
                }
            }
        }
    }

    /// 1 文字消す。かなになったあとは、かな 1 文字ずつ。
    mutating func deleteLast() {
        if rest.isEmpty { _ = kana.popLast() } else { rest.removeLast() }
    }

    // MARK: 綴りの表

    private static let table: [String: String] = {
        var t = ["nn": "ん", "xn": "ん", "-": "ー"]
        func add(_ s: String) {
            let w = s.split(whereSeparator: \.isWhitespace).map(String.init)
            for i in stride(from: 0, to: w.count, by: 2) { t[w[i]] = w[i + 1] }
        }
        // 子音ごとの、a i u e o
        let rows = [("", "あいうえお"), ("k", "かきくけこ"), ("s", "さしすせそ"), ("t", "たちつてと"), ("n", "なにぬねの"), ("h", "はひふへほ"), ("m", "まみむめも"),
                    ("r", "らりるれろ"), ("g", "がぎぐげご"), ("z", "ざじずぜぞ"), ("d", "だぢづでど"), ("b", "ばびぶべぼ"), ("p", "ぱぴぷぺぽ"), ("x", "ぁぃぅぇぉ"), ("l", "ぁぃぅぇぉ")]
        for (c, kana) in rows { for (v, k) in zip("aiueo", kana) { t[c + String(v)] = String(k) } }
        // 子音ごとの、ゃ ぃ ゅ ぇ ょ
        let small = [("ky", "き"), ("sy", "し"), ("ty", "ち"), ("cy", "ち"), ("ny", "に"), ("hy", "ひ"), ("my", "み"), ("ry", "り"), ("gy", "ぎ"), ("zy", "じ"), ("jy", "じ"), ("dy", "ぢ"),
                     ("by", "び"), ("py", "ぴ")]
        for (c, k) in small { for (v, y) in zip("aiueo", "ゃぃゅぇょ") { t[c + String(v)] = k + String(y) } }
        add("""
            shi し chi ち tsu つ fu ふ ji じ ya や yu ゆ yo よ wa わ wo を wi うぃ we うぇ wha うぁ who うぉ ye いぇ ca か cu く co こ
            sha しゃ shu しゅ she しぇ sho しょ cha ちゃ chu ちゅ che ちぇ cho ちょ ja じゃ ju じゅ je じぇ jo じょ
            fa ふぁ fi ふぃ fe ふぇ fo ふぉ fyu ふゅ va ゔぁ vi ゔぃ vu ゔ ve ゔぇ vo ゔぉ
            tha てゃ thi てぃ thu てゅ the てぇ tho てょ dha でゃ dhi でぃ dhu でゅ dhe でぇ dho でょ twu とぅ dwu どぅ
            tsa つぁ tsi つぃ tse つぇ tso つぉ kwa くぁ kwi くぃ kwe くぇ kwo くぉ gwa ぐぁ
            xtu っ ltu っ xtsu っ ltsu っ xya ゃ xyu ゅ xyo ょ lya ゃ lyu ゅ lyo ょ xwa ゎ lwa ゎ
            """)
        return t
    }()

    /// 表の綴りの、途中までの形。
    private static let beginnings = Set(table.keys.flatMap { key in key.indices.dropFirst().map { String(key[..<$0]) } })
}
