import UIKit

/// なぞり入力のキーボード。なぞっている間も、それまでの線を iPhone の中のモデルで文にし、確定前の文として入力欄に出す。
/// 線が増えるたびに、文の最初から読み直す。改行のキーか、候補を押すと決まる。
/// キーを 1 つずつ押したときは、ふつうのローマ字入力になる。打った文字と線は、1 つの文の中で混ぜてよい：切り替わった所までの文は、見えている形で残す。
final class KeyboardViewController: UIInputViewController {
    private let bar = CandidateBar()
    private let canvas = KeyCanvasView()
    private let list = CandidateList()
    private let menu = ModeMenu()
    /// 長押しのメニューで、指が乗っている所。
    private var menuPoint: CGPoint?
    private let reader = DeviceReader.shared
    private var session = StrokeSession()
    private var conversion = Conversion()
    /// 続きの前にある、もう変えない文：後ろの文字を消して残した文や、線と打った文字が切り替わる所までの文。
    private var base: DeviceReader.Base?
    /// 打っている途中の文字（base の続き）。
    private var typed = RomajiInput()
    /// いま見えている候補を読んだ線。
    private var strokesRead: [[[Double]]] = []
    private var lastDraft: TimeInterval = 0
    private var holdTimer: Timer?

    private static let modeKey = "keyboard_mode"
    private static let draftInterval = 0.2           // なぞっている途中で読み直す間隔（秒）
    /// 確定前の文がないときに並べる。モデルは句読点を書かないので、ここから入れる。
    private static let marks = ["。", "、", "？", "！", "…", "「", "」", "ー", "〜", "・"]
    private static let emoji = "😀😂🥹😊😍🥰😘😎🤔😴😭😢😡😱🥳🤩🙏👍👎👏🙌💪👋✌️❤️💕✨🔥🎉🎂🌸☀️☔️❄️🌙⭐️🍚🍜🍺☕️🚃🚗✈️🏠📱💻📚✏️".map(String.init)

    override func viewDidLoad() {
        super.viewDidLoad()
        view.backgroundColor = .clear                // うしろは OS のキーボードの地（角の丸いガラス）に任せる

        for v in [bar, canvas, list, menu] {
            v.translatesAutoresizingMaskIntoConstraints = false
            view.addSubview(v)
        }
        list.isHidden = true
        // 高さは OS 側の仮の制約とぶつかることがあるので、少しだけ優先度を下げる
        let height = canvas.heightAnchor.constraint(equalToConstant: KeyboardGeometry.height)
        height.priority = .init(999)
        NSLayoutConstraint.activate([
            bar.topAnchor.constraint(equalTo: view.topAnchor),
            bar.leadingAnchor.constraint(equalTo: view.leadingAnchor),
            bar.trailingAnchor.constraint(equalTo: view.trailingAnchor),
            bar.heightAnchor.constraint(equalToConstant: CandidateBar.height),
            canvas.topAnchor.constraint(equalTo: bar.bottomAnchor),
            canvas.leadingAnchor.constraint(equalTo: view.leadingAnchor),
            canvas.trailingAnchor.constraint(equalTo: view.trailingAnchor),
            canvas.bottomAnchor.constraint(equalTo: view.bottomAnchor),
            height,
            list.topAnchor.constraint(equalTo: view.topAnchor, constant: 4),       // 候補の帯の場所から始める。右の ⌄ の列はあけておく
            list.leadingAnchor.constraint(equalTo: canvas.leadingAnchor),
            list.trailingAnchor.constraint(equalTo: canvas.trailingAnchor, constant: -CandidateBar.expandWidth),
            list.bottomAnchor.constraint(equalTo: canvas.bottomAnchor),
            menu.topAnchor.constraint(equalTo: view.topAnchor),
            menu.leadingAnchor.constraint(equalTo: view.leadingAnchor),
            menu.trailingAnchor.constraint(equalTo: view.trailingAnchor),
            menu.bottomAnchor.constraint(equalTo: view.bottomAnchor),
        ])

        canvas.delegate = self
        canvas.mode = UserDefaults.standard.string(forKey: Self.modeKey).flatMap(KeyboardMode.init) ?? .full
        bar.onSelect = { [weak self] in self?.choose($0) }
        bar.onCorrect = { [weak self] in self?.correct() }
        menu.onSelect = { [weak self] in self?.setMode($0) }
        bar.onToggleList = { [weak self] in self?.toggleList() }
        #if DEBUG
        bar.onInspect = { [weak self] in self?.showMemory() }
        #endif
        refresh()
        reader.prepare()
        #if DEBUG
        MeterLog.write("起動 " + MemoryReport.text())
        #endif
    }

    override func didReceiveMemoryWarning() {
        super.didReceiveMemoryWarning()
        #if DEBUG
        MeterLog.write("メモリの警告 " + MemoryReport.text())
        #endif
        reader.release()
    }

    override func viewWillLayoutSubviews() {
        super.viewWillLayoutSubviews()
        canvas.showsGlobe = needsInputModeSwitchKey
    }

    override func viewWillDisappear(_ animated: Bool) {
        super.viewWillDisappear(animated)
        stopHolding()
        menu.close()
        closeList()
        canvas.page = .letters
        if conversion.current != nil { textDocumentProxy.unmarkText() }      // 標準のキーボードと同じく、見えている文のまま決める
        forget()                                     // 別の入力欄に移ったとき、前の線を残さない
        refresh()
    }

    /// 確定前の文か線があるか。
    private var isPending: Bool { session.hasPieces || base != nil || !typed.isEmpty }

    private func forget() {
        session = StrokeSession()
        conversion.clear()
        base = nil
        typed = RomajiInput()
    }

    // MARK: 読み取り

    /// たまった線を、全部まとめて読み直す。isDraft：まだなぞっている途中（候補を減らして、速く読む）。
    private func requestReading(isDraft: Bool = false) {
        let strokes = isDraft ? session.visible : session.pieces
        let seq = conversion.request()
        lastDraft = ProcessInfo.processInfo.systemUptime
        refresh()
        Task { [weak self, reader, base] in
            let asked = Date()
            let result = await reader.read(strokes, after: base, seq: seq, isDraft: isDraft)
            #if DEBUG
            if case .success = result {
                MeterLog.write(String(format: "%@ 計算 %.2f 秒・待ち %.2f 秒 %@ ", isDraft ? "途中" : "最後", reader.lastDuration, Date().timeIntervalSince(asked), reader.usesGPU ? "GPU" : "CPU") + MemoryReport.text())
            }
            #endif
            self?.received(result, seq: seq)
        }
    }

    private func received(_ result: Result<DeviceReader.Answer, ReaderError>, seq: Int) {
        let confirms = conversion.confirmsWhenReady
        guard conversion.receive(result.map(\.readings), seq: seq) else { return }
        if case .success(let answer) = result { strokesRead = answer.strokes }
        if !typed.isEmpty {                          // 読んでいる間に、次の文字を打った
            let selects = conversion.selectsWhenReady
            keepStrokes()
            requestConversion()
            if confirms { confirm() } else if selects { conversion.selectWhenReady() }
            return
        }
        if confirms, conversion.current != nil { return confirm() }
        showUnconfirmed(conversion.current?.text ?? base?.kept ?? "")
        refresh()
    }

    /// 確定前の文（下線つき）を、入力欄に出す。
    private func showUnconfirmed(_ text: String) {
        textDocumentProxy.setMarkedText(text, selectedRange: NSRange(location: text.utf16.count, length: 0))
    }

    // MARK: 1 文字ずつ打つ

    private func type(_ letter: String) {
        if conversion.isChoosing { keepTyped() }     // 選んだ変換はそのまま残して、続きを打つ
        letter.forEach { typed.type($0) }
        if session.hasPieces {
            if conversion.isWaiting { return showUnconfirmed(shownText) }       // 前の線をまだ読んでいる：答えが出たら、続きに足す
            keepStrokes()
        }
        requestConversion()
    }

    /// 打った文字を、漢字かな交じりの候補にする。見せておくのは、打ったままのかな。
    private func requestConversion() {
        let kept = base?.kept ?? "", kana = typed.finished == typed.text ? typed.kana : typed.finished, rest = typed.finished.dropFirst(kana.count)
        let seq = conversion.type(kept + typed.finished)
        showUnconfirmed(shownText)
        refresh()
        Task { [weak self, reader] in
            var texts: [String] = []                 // 変換できなくても、かなのまま続けられる
            if !kana.isEmpty { texts = (try? await reader.convert(kana, seq: seq).get()) ?? [] }
            texts.append(kana.applyingTransform(.hiraganaToKatakana, reverse: false) ?? kana)
            #if DEBUG
            MeterLog.write(String(format: "変換 計算 %.2f 秒 %@ ", reader.lastDuration, reader.usesGPU ? "GPU" : "CPU") + MemoryReport.text())
            #endif
            guard let self, self.conversion.receive(texts.map { kept + $0 + rest }, seq: seq) else { return }
            if self.conversion.isChoosing { self.showUnconfirmed(self.shownText) }
            self.refresh()
        }
    }

    /// 線を読んだ文を、打った文字の前に残す。読めなかった線は捨てる。
    private func keepStrokes() {
        if let shown = conversion.current { base = .init(strokes: strokesRead, reading: shown, kept: shown.text) }
        session.dropPieces()
    }

    /// 打った文字を、いま見えている形で、次の線の前に残す。
    private func keepTyped() {
        guard !typed.isEmpty else { return }
        let text = session.hasPieces ? shownText : conversion.current?.text ?? shownText
        base = .init(strokes: [], reading: Reading(kana: "", text: text), kept: text)
        typed = RomajiInput()
        session.dropPieces()
        conversion.shorten(to: text)
    }

    /// 確定前の文として、入力欄に見せる形。
    private var shownText: String {
        guard !typed.isEmpty else { return conversion.current?.text ?? base?.kept ?? "" }
        if session.hasPieces { return (conversion.current?.text ?? base?.kept ?? "") + typed.text }
        return conversion.isChoosing ? conversion.current?.text ?? "" : (base?.kept ?? "") + typed.text
    }

    /// 打った文字を 1 つ消す。変換の候補を選んでいたら、かなに戻すだけ。
    private func deleteTyped() {
        if !conversion.isChoosing { typed.deleteLast() }
        if !typed.isEmpty {
            if session.hasPieces { return showUnconfirmed(shownText) }           // 前の線をまだ読んでいる
            return requestConversion()
        }
        guard !session.hasPieces else { return showUnconfirmed(shownText) }
        if let kept = base?.kept { conversion.shorten(to: kept) } else { conversion.clear() }
        showUnconfirmed(shownText)
        if base == nil { textDocumentProxy.unmarkText() }
        refresh()
    }

    // MARK: 消す・決める

    /// 1 文字消す。確定前の文なら、その最後の 1 文字。残した文は変えずに、続きをなぞれる。
    private func deleteOne() {
        guard session.active == nil else { return }
        guard isPending else { return textDocumentProxy.deleteBackward() }
        guard typed.isEmpty else { return deleteTyped() }
        if let shown = conversion.current, !shown.text.isEmpty {
            // 最後に読んでから線が増えていれば、いま見えている文から始める
            if base == nil || session.hasPieces { base = .init(strokes: strokesRead, reading: shown, kept: shown.text) }
            base?.kept.removeLast()
        } else if !session.hasPieces {
            base = nil
        }                                            // 読めなかった線があるときは、その線だけをまとめて消す
        session = StrokeSession()
        if let kept = base?.kept, !kept.isEmpty {
            conversion.shorten(to: kept)
            showUnconfirmed(kept)
        } else {
            base = nil
            conversion.clear()
            showUnconfirmed("")
            textDocumentProxy.unmarkText()
        }
        refresh()
    }

    private func confirm() {
        guard session.active == nil, isPending else { return }
        if conversion.isWaiting, typed.isEmpty || session.hasPieces { return conversion.confirmWhenReady() }       // 最後の線をまだ読んでいる：答えが出たら決める
        guard let text = conversion.current?.text else { return requestReading() }      // 前は読めなかった：もう一度読む
        commit(text)
    }

    private func commit(_ text: String) {
        showUnconfirmed("")                          // 確定前の文を消してから入れる。そのまま入れると二重になり、unmarkText だけだと下線が見た目に残る
        textDocumentProxy.insertText(text)
        let input = session.confirm(geometry: canvas.geometry, at: ProcessInfo.processInfo.systemUptime)
        forget()
        #if DEBUG && targetEnvironment(simulator)
        if let input { DebugDump.write(input) }
        #else
        _ = input
        #endif
        closeList()
        refresh()
    }

    /// 候補を押した：その場で決まる。確定前の文がなければ、記号を入れる。
    private func choose(_ index: Int) {
        guard showsCandidates else {
            insert(Self.marks[index])
            return closeList()
        }
        guard session.active == nil, typed.isEmpty || !conversion.isWaiting else { return }      // 打った直後の帯は、まだ 1 つ前の候補
        conversion.select(index)
        if let text = conversion.current?.text { commit(text) }
    }

    /// 数字・記号などを入れる。確定前の文があれば、先に決める。
    private func insert(_ text: String) {
        guard session.active == nil else { return }
        if !typed.isEmpty, session.hasPieces { commit(shownText) } else if let pending = conversion.current?.text { commit(pending) }
        textDocumentProxy.insertText(text)
    }

    // MARK: 画面

    /// 帯に文の候補を並べるか（並べないときは、記号）。
    private var showsCandidates: Bool { !conversion.candidates.isEmpty && (!session.visible.isEmpty || !typed.isEmpty) }

    /// 帯に並べる文。打った文字の候補には、前に残した文を付けない。
    private var shownCandidates: [String] {
        let hidden = typed.isEmpty ? 0 : base?.kept.count ?? 0
        return conversion.candidates.map { String($0.text.dropFirst(hidden)) }
    }

    private func refresh() {
        if let problem = conversion.problem {
            bar.show(problem: problem)
        } else if !showsCandidates {                 // 最初の候補が出るまでは、前の並びのまま
            bar.show(Self.marks, chosen: nil)
        } else if typed.isEmpty || !conversion.isWaiting {                     // 打つたびに帯がちらつかないように、答えが出てから替える
            bar.show(shownCandidates, chosen: conversion.isChoosing ? conversion.selected : nil,
                     correctionTitle: correctionTitle)
        }
    }

    // すでに残した文や手打ちの部分には触れない。最後の線の計算が終わってから表示する。
    private var correctionTitle: String? {
        guard typed.isEmpty, session.hasPieces, session.active == nil, base == nil, !conversion.isWaiting else { return nil }
        if conversion.hasCorrection { return "戻す" }
        return conversion.corrections.isEmpty ? nil : "直す"
    }

    private func correct() {
        guard list.isHidden, correctionTitle != nil else { return }
        if conversion.hasCorrection {
            conversion.undoCorrection()
            showUnconfirmed(shownText)
            refresh()
            return
        }
        let edits = conversion.corrections, seq = conversion.seq
        openList(edits.map(\.label), fontSize: 16) { [weak self] i in
            guard let self, !self.list.isHidden, edits.indices.contains(i) else { return }
            self.closeList()
            guard self.correctionTitle != nil, self.conversion.preview(edits[i], seq: seq) else { return }
            self.showUnconfirmed(self.shownText)
            self.refresh()
        }
    }

    private func toggleList() {
        if !list.isHidden { return closeList() }
        openList(showsCandidates ? shownCandidates : Self.marks) { [weak self] in self?.choose($0) }
    }

    private func openList(_ items: [String], fontSize: CGFloat = 18.3, onSelect: @escaping (Int) -> Void) {
        list.show(items, fontSize: fontSize, onSelect: onSelect)
        list.isHidden = false
        canvas.isHidden = true
        bar.setExpanded(true)
    }

    private func closeList() {
        list.isHidden = true
        canvas.isHidden = false
        bar.setExpanded(false)
    }

    /// キーボードの寄せ方を変える。次に開いたときも、その形で始まる。
    private func setMode(_ mode: KeyboardMode) {
        guard session.active == nil else { return }
        canvas.mode = mode
        UserDefaults.standard.set(mode.rawValue, forKey: Self.modeKey)
    }

    private func openMenu(above key: FunctionKey) {
        guard let frame = canvas.geometry.frame(of: key) else { return }
        menuPoint = nil
        menu.open(above: canvas.convert(frame, to: menu), current: canvas.mode)
    }

    #if DEBUG
    private func showMemory() {
        bar.show(problem: MemoryReport.text() + String(format: "・直前 %.2f 秒（%@）", reader.lastDuration, reader.usesGPU ? "GPU" : "CPU"))
    }
    #endif

    // MARK: 長押し

    private func startDeleting() {
        deleteOne()
        holdTimer = Timer.scheduledTimer(withTimeInterval: 0.5, repeats: false) { [weak self] _ in
            self?.holdTimer = Timer.scheduledTimer(withTimeInterval: 0.1, repeats: true) { [weak self] _ in
                self?.deleteOne()
            }
        }
    }

    private func stopHolding() {
        holdTimer?.invalidate()
        holdTimer = nil
    }
}

extension KeyboardViewController: KeyCanvasViewDelegate {
    func canvasStrokeBegan(at time: TimeInterval) {
        if conversion.hasCorrection, let corrected = conversion.current {
            // 訂正済みの部分を次の読み直しで上書きしない。
            base = .init(strokes: [], reading: corrected, kept: corrected.text)
            session.dropPieces()
            conversion.shorten(to: corrected.text)
            refresh()
        }
        conversion.keepGoing()
        session.begin(at: time)
        lastDraft = time
    }

    func canvasStrokeMoved(to points: [(x: Double, y: Double, time: TimeInterval)]) {
        for p in points { session.append(x: p.x, y: p.y, at: p.time) }
        guard session.active?.hasMoved == true else { return }
        keepTyped()
        let isDue = ProcessInfo.processInfo.systemUptime - lastDraft > Self.draftInterval
        if isDue, !conversion.isWaiting { requestReading(isDraft: true) }
    }

    func canvasStrokeEnded(type: String, at time: TimeInterval, from key: String) {
        session.end(type: type, at: time)
        if !session.dropTap() { return requestReading() }
        if type == "up" { self.type(key) }
    }

    func canvasTyped(_ text: String) {
        insert(text)
        if canvas.page == .capitals { canvas.page = .letters }
    }

    func canvasPressed(_ key: FunctionKey) {
        switch key {
        case .delete: startDeleting()
        case .numbers, .emoji:                       // 長押しで、寄せ方を選ぶ
            holdTimer = Timer.scheduledTimer(withTimeInterval: 0.45, repeats: false) { [weak self] _ in
                self?.holdTimer = nil
                self?.openMenu(above: key)
            }
        default: break
        }
    }

    func canvasDragged(_ key: FunctionKey, to p: CGPoint) {
        guard !menu.isHidden else { return }
        menuPoint = canvas.convert(p, to: menu)
        menu.highlight(menuPoint)
    }

    /// 長押しのメニューを出したまま、指を離した。絵の上なら、それに決める。そうでなければ、出したままにする。
    private func releaseMenu() {
        guard let mode = menuPoint.flatMap(menu.mode) else { return }
        menu.close()
        setMode(mode)
    }

    func canvasReleased(_ key: FunctionKey) {
        switch key {
        case .delete: stopHolding()
        case .enter: if isPending { confirm() } else { textDocumentProxy.insertText("\n") }
        case .space:
            if isPending {
                if !typed.isEmpty, conversion.isWaiting { return conversion.selectWhenReady() }
                guard showsCandidates else { return }
                conversion.selectNext()
                showUnconfirmed(conversion.current?.text ?? "")
                refresh()
            } else {
                textDocumentProxy.insertText(" ")
            }
        case .globe: advanceToNextInputMode()
        case .chevron: setMode(.full)
        case .emoji:
            guard holdTimer != nil else { return releaseMenu() }
            stopHolding()
            openList(Self.emoji, fontSize: 28) { [weak self] in self?.insert(Self.emoji[$0]) }
        case .numbers:
            guard holdTimer != nil else { return releaseMenu() }
            stopHolding()
            canvas.page = canvas.page == .letters || canvas.page == .capitals ? .numbers : .letters
        case .shift:
            canvas.page = switch canvas.page {
            case .letters: .capitals
            case .capitals: .letters
            case .numbers: .symbols
            case .symbols: .numbers
            }
        }
    }
}
