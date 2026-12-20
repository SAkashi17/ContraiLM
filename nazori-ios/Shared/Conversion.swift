/// 読み取った文の候補 1 つ。
struct Reading: Equatable {
    /// 読み（カタカナ）。分からないときは空。
    let kana: String
    let text: String
}

/// 確定前の文の状態：候補、選んでいる候補、読み取り中か。画面も計算も持たない。
struct Conversion: Equatable {
    private(set) var candidates: [Reading] = []
    private(set) var selected = 0
    /// 空白のキーで候補を選び始めたか（選ぶまでは、どの候補にも色を付けない）。
    private(set) var isChoosing = false
    private(set) var isWaiting = false
    /// 読めなかった理由。次に頼むまで残る。
    private(set) var problem: String?
    /// 読み取り中に「確定」を押したか。答えが出たら、そのまま確定する。
    private(set) var confirmsWhenReady = false
    private(set) var selectsWhenReady = false
    /// いちばん新しく頼んだ番号。確定しても戻さない（古い答えを、次の文のものと取り違えないため）。
    private(set) var seq = 0

    /// いま選んでいる候補。
    var current: Reading? { candidates.indices.contains(selected) ? candidates[selected] : nil }

    private struct BeforeEdit: Equatable {
        let candidates: [Reading]
        let selected: Int
        let isChoosing: Bool
    }
    private var original: BeforeEdit?
    var hasCorrection: Bool { original != nil }
    var corrections: [LocalCorrection] {
        guard !isWaiting, !hasCorrection, let current else { return [] }
        return LocalCorrection.options(for: current, among: candidates)
    }

    /// 新しい線の答えに古い一覧の訂正を適用しない。決めるまでは元に戻せる。
    mutating func preview(_ edit: LocalCorrection, seq: Int) -> Bool {
        guard self.seq == seq, corrections.contains(edit) else { return false }
        original = BeforeEdit(candidates: candidates, selected: selected, isChoosing: isChoosing)
        candidates = [Reading(kana: "", text: edit.text)]
        selected = 0
        isChoosing = true
        return true
    }

    mutating func undoCorrection() {
        guard let original else { return }
        candidates = original.candidates
        selected = original.selected
        isChoosing = original.isChoosing
        self.original = nil
    }

    /// 線が増えた・減ったので、読み直しを頼む。返すのは、頼んだ番号。前の候補は、答えが出るまで見せておく。
    mutating func request() -> Int {
        original = nil
        seq += 1
        isWaiting = true
        problem = nil
        return seq
    }

    /// 答えが出た。いちばん新しい番号の答えだけを使う。使ったら true。
    mutating func receive(_ result: Result<[Reading], ReaderError>, seq: Int) -> Bool {
        guard seq == self.seq, isWaiting else { return false }
        isWaiting = false
        switch result {
        case .success(let readings) where !readings.isEmpty:
            candidates = readings
            selected = 0
            isChoosing = false
        case .success:
            fail("読み取れませんでした。線を消して、もう一度なぞってください")
        case .failure(let error):
            fail(error.message)
        }
        return true
    }

    /// 文字を打った・消した：打ったままの文をすぐ見せて、その変換を頼む。返すのは、頼んだ番号。
    mutating func type(_ text: String) -> Int {
        shorten(to: text)
        return request()
    }

    /// 打った文字の変換の答えが出た。打ったままの文の後ろに並べる。使ったら true。
    mutating func receive(_ converted: [String], seq: Int) -> Bool {
        guard seq == self.seq, isWaiting else { return false }
        isWaiting = false
        for text in converted where !candidates.contains(where: { $0.text == text }) { candidates.append(Reading(kana: "", text: text)) }
        if selectsWhenReady { selectNext() }
        return true
    }

    /// 変換の答えが出る前に空白のキーを押した：答えが出たら、最初の変換を選ぶ。
    mutating func selectWhenReady() { selectsWhenReady = isWaiting }

    mutating func select(_ index: Int) {
        if candidates.indices.contains(index) { selected = index }
    }

    mutating func selectNext() {
        guard !candidates.isEmpty else { return }
        selected = (selected + 1) % candidates.count
        isChoosing = true
        selectsWhenReady = false
    }

    /// 後ろの文字を消した：残した文だけにする。読み取り中の答えは、もう使わない。
    mutating func shorten(to text: String) {
        clear()
        candidates = [Reading(kana: "", text: text)]
    }

    mutating func confirmWhenReady() { confirmsWhenReady = isWaiting }

    /// 「確定」のあと、答えが出る前に次の線をなぞり始めた：文の続きとみなして、確定を取り消す。
    mutating func keepGoing() { confirmsWhenReady = false }

    /// 線がなくなった、または確定した。番号だけは続きから使う。
    mutating func clear() {
        let next = seq + 1
        self = Conversion()
        seq = next
    }

    /// 前の線で読んだ候補は、今の線と合わないので残さない。
    private mutating func fail(_ reason: String) {
        candidates = []
        selected = 0
        confirmsWhenReady = false
        problem = reason
    }
}
