/// 確定前の文の状態：候補、選んでいる候補、返事を待っているか。画面も通信も持たない。
struct Conversion: Equatable {
    private(set) var candidates: [String] = []
    private(set) var selected = 0
    private(set) var isWaiting = false
    /// 読めなかった理由。次に送るまで残る。
    private(set) var problem: String?
    /// 返事を待っている間に「確定」を押したか。届いたら、そのまま確定する。
    private(set) var confirmsWhenReady = false
    /// いちばん新しく送った番号。確定しても戻さない（古い返事を、次の文のものと取り違えないため）。
    private(set) var seq = 0

    /// いま選んでいる文。
    var text: String? { candidates.indices.contains(selected) ? candidates[selected] : nil }

    /// 線が増えた・減ったので、読み直しを頼む。返すのは、送る番号。前の候補は、返事が届くまで見せておく。
    mutating func request() -> Int {
        seq += 1
        isWaiting = true
        problem = nil
        return seq
    }

    /// 返事が届いた。いちばん新しい番号の返事だけを使う。使ったら true。
    mutating func receive(_ result: Result<ReadResult, ReaderError>, seq: Int) -> Bool {
        guard seq == self.seq, isWaiting else { return false }
        isWaiting = false
        switch result {
        case .success(let r) where !r.texts.isEmpty:
            candidates = r.texts
            selected = 0
        case .success:
            fail("読み取れませんでした。線を消して、もう一度なぞってください")
        case .failure(let error):
            fail(error.message)
        }
        return true
    }

    mutating func select(_ index: Int) {
        if candidates.indices.contains(index) { selected = index }
    }

    mutating func selectNext() {
        if !candidates.isEmpty { selected = (selected + 1) % candidates.count }
    }

    mutating func confirmWhenReady() { confirmsWhenReady = isWaiting }

    /// 「確定」のあと、返事が届く前に次の線をなぞり始めた：文の続きとみなして、確定を取り消す。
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
