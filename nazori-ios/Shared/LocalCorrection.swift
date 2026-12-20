/// 確定前の表記の一か所だけを置き換える。範囲は Swift の Character 単位。
struct LocalCorrection: Equatable {
    let original: String
    let range: Range<Int>
    let replacement: String

    var text: String {
        String(original.prefix(range.lowerBound)) + replacement + original.dropFirst(range.upperBound)
    }

    /// 同じ助詞が何度も出るときも、位置と前後で区別できるようにする。
    var label: String {
        let start = max(0, range.lowerBound - 2)
        let left = original.dropFirst(start).prefix(range.lowerBound - start)
        let right = original.dropFirst(range.upperBound).prefix(2)
        let old = original.dropFirst(range.lowerBound).prefix(range.count)
        let before = old.isEmpty ? "" : "【\(old)】"
        let after = replacement.isEmpty ? "" : "【\(replacement)】"
        return "\(range.lowerBound + 1)文字目  \(left)\(before)\(right) → \(left)\(after)\(right)"
    }

    static func options(for selected: Reading, among candidates: [Reading]) -> [Self] {
        let source = selected.text
        guard !source.isEmpty else { return [] }
        var result: [Self] = []
        var seen: Set<String> = [source]
        func offer(_ range: Range<Int>, _ replacement: String) {
            let edit = Self(original: source, range: range, replacement: replacement)
            if !edit.text.isEmpty, seen.insert(edit.text).inserted { result.append(edit) }
        }

        // 読みの「ハ」「ガ」から漢字の位置を推測しない。画面上の仮名だけを変える。
        let swaps: [Character: String] = ["は":"が", "が":"は", "ハ":"ガ", "ガ":"ハ"]
        for (i, c) in source.enumerated() {
            if let change = swaps[c] { offer(i..<(i + 1), change) }
        }

        // 読みが一文字の挿入・削除・置換で、表記も局所的に変わる候補。
        // 例「来て → 切って」。先頭と末尾の共通部分を残し、広範囲の書き換えは省く。
        guard !selected.kana.isEmpty else { return result }
        for other in candidates where !other.kana.isEmpty && !seen.contains(other.text) {
            let kana = difference(selected.kana, other.kana)
            guard max(kana.range.count, kana.new.count) == 1 else { continue }
            let diff = difference(source, other.text)
            guard max(diff.range.count, diff.new.count) <= 2 else { continue }
            offer(diff.range, diff.new)
        }
        return result
    }

    private static func difference(_ a: String, _ b: String) -> (range: Range<Int>, new: String) {
        let left = zip(a, b).prefix(while: { $0 == $1 }).count
        let right = zip(a.dropFirst(left).reversed(), b.dropFirst(left).reversed()).prefix(while: { $0 == $1 }).count
        return (left..<(a.count - right), String(b.dropFirst(left).dropLast(right)))
    }
}
