import UIKit

/// なぞり入力のキーボード。指を離すたびに、それまでの線を Mac のサーバーに送って文にし、確定前の文として入力欄に出す。
/// 線が増えるたびに、文の最初から読み直す。「確定」で決まる。
final class KeyboardViewController: UIInputViewController {
    private let bar = TopBarView()
    private let canvas = KeyCanvasView()
    private let reader = ReaderClient()
    private var session = StrokeSession()
    private var conversion = Conversion()
    private var deleteTimer: Timer?

    private static let modeKey = "keyboard_mode"

    override func viewDidLoad() {
        super.viewDidLoad()
        view.backgroundColor = Palette.background

        for v in [bar, canvas] {
            v.translatesAutoresizingMaskIntoConstraints = false
            view.addSubview(v)
        }
        // 高さは OS 側の仮の制約とぶつかることがあるので、少しだけ優先度を下げる
        let height = canvas.heightAnchor.constraint(equalToConstant: KeyboardGeometry.height)
        height.priority = .init(999)
        NSLayoutConstraint.activate([
            bar.topAnchor.constraint(equalTo: view.topAnchor),
            bar.leadingAnchor.constraint(equalTo: view.leadingAnchor),
            bar.trailingAnchor.constraint(equalTo: view.trailingAnchor),
            bar.heightAnchor.constraint(equalToConstant: TopBarView.height),
            canvas.topAnchor.constraint(equalTo: bar.bottomAnchor),
            canvas.leadingAnchor.constraint(equalTo: view.leadingAnchor),
            canvas.trailingAnchor.constraint(equalTo: view.trailingAnchor),
            canvas.bottomAnchor.constraint(equalTo: view.bottomAnchor),
            height,
        ])

        canvas.delegate = self
        canvas.mode = UserDefaults.standard.string(forKey: Self.modeKey).flatMap(KeyboardMode.init) ?? .full
        bar.onSelect = { [weak self] in self?.select($0) }
        bar.onConfirm = { [weak self] in self?.confirm() }
        bar.onToggleMode = { [weak self] in self?.toggleMode() }
        #if DEBUG
        bar.onMessageLongPress = { [weak self] in self?.showMemory() }
        #endif
        refresh()
    }

    override func viewWillAppear(_ animated: Bool) {
        super.viewWillAppear(animated)
        matchAppearance()
    }

    override func textDidChange(_ textInput: UITextInput?) {
        super.textDidChange(textInput)
        matchAppearance()
    }

    /// 画面は明るくても、キーボードだけ暗くするアプリがあるので、入力欄の指定に合わせる。
    private func matchAppearance() {
        overrideUserInterfaceStyle = textDocumentProxy.keyboardAppearance == .dark ? .dark : .unspecified
    }

    override func viewWillLayoutSubviews() {
        super.viewWillLayoutSubviews()
        canvas.showsGlobe = needsInputModeSwitchKey
    }

    override func viewDidLayoutSubviews() {
        super.viewDidLayoutSubviews()
        canvas.show(session.visible)                 // 画面の幅が変わったら、線も引き直す
    }

    override func viewWillDisappear(_ animated: Bool) {
        super.viewWillDisappear(animated)
        stopDeleting()
        if conversion.text != nil { textDocumentProxy.unmarkText() }      // 標準のキーボードと同じく、見えている文のまま決める
        session = StrokeSession()                    // 別の入力欄に移ったとき、前の線を残さない
        conversion.clear()
        refresh()
    }

    // MARK: 入力

    private func undoLast() {
        guard session.active == nil else { return }
        session.undoLast(at: ProcessInfo.processInfo.systemUptime)
        if session.hasPieces {
            requestReading()
        } else {
            conversion.clear()
            showUnconfirmed("")
            textDocumentProxy.unmarkText()
            refresh()
        }
    }

    /// たまった線を全部送って、読み直してもらう。
    private func requestReading() {
        let strokes = session.pieces
        let seq = conversion.request()
        refresh()
        guard hasFullAccess else { return received(.failure(.noFullAccess), seq: seq) }
        Task { [weak self, reader] in
            let result = await reader.read(strokes, seq: seq)
            self?.received(result, seq: seq)
        }
    }

    private func received(_ result: Result<ReadResult, ReaderError>, seq: Int) {
        let confirms = conversion.confirmsWhenReady
        guard conversion.receive(result, seq: seq) else { return }
        if confirms, conversion.text != nil { return confirm() }
        showUnconfirmed(conversion.text ?? "")
        refresh()
    }

    /// 確定前の文（下線つき）を、入力欄に出す。
    private func showUnconfirmed(_ text: String) {
        textDocumentProxy.setMarkedText(text, selectedRange: NSRange(location: text.utf16.count, length: 0))
    }

    private func select(_ index: Int) {
        conversion.select(index)
        showUnconfirmed(conversion.text ?? "")
        refresh()
    }

    private func confirm() {
        guard session.active == nil, session.hasPieces else { return }
        if conversion.isWaiting {                    // 最後の線の返事がまだ：届いたら決める
            conversion.confirmWhenReady()
            return refresh()
        }
        guard let text = conversion.text else { return requestReading() }     // 前は読めなかった：もう一度送る
        showUnconfirmed("")                          // 確定前の文を消してから入れる。そのまま入れると二重になり、unmarkText だけだと下線が見た目に残る
        textDocumentProxy.insertText(text)
        guard let input = session.confirm(geometry: canvas.geometry, at: ProcessInfo.processInfo.systemUptime) else { return }
        conversion.clear()
        #if DEBUG && targetEnvironment(simulator)
        DebugDump.write(input)
        #else
        _ = input
        #endif
        refresh()
    }

    private func toggleMode(to mode: KeyboardMode? = nil) {
        guard session.active == nil else { return }
        let next: KeyboardMode = mode ?? (canvas.mode == .full ? .right : canvas.mode == .right ? .left : .full)
        canvas.mode = next
        UserDefaults.standard.set(next.rawValue, forKey: Self.modeKey)
        refresh()
    }

    private func refresh() {
        canvas.hasPending = session.hasPieces
        canvas.show(session.visible)
        bar.update(barContent, mode: canvas.mode, isWaiting: conversion.isWaiting, canConfirm: session.hasPieces)
    }

    private var barContent: TopBarView.Content {
        if let problem = conversion.problem { return .message(problem, isProblem: true) }
        if !conversion.candidates.isEmpty { return .candidates(conversion.candidates, selected: conversion.selected) }
        if !session.visible.isEmpty { return .message(conversion.isWaiting ? "読み取り中…" : "指を離すと読み取ります") }
        return .message("なぞって入力（指を離しても続けられます）")
    }

    #if DEBUG
    private func showMemory() {
        bar.update(.message(MemoryReport.text()), mode: canvas.mode, isWaiting: conversion.isWaiting, canConfirm: session.hasPieces)
    }
    #endif

    // MARK: 削除の長押し

    private func startDeleting() {
        textDocumentProxy.deleteBackward()
        deleteTimer = Timer.scheduledTimer(withTimeInterval: 0.5, repeats: false) { [weak self] _ in
            self?.deleteTimer = Timer.scheduledTimer(withTimeInterval: 0.1, repeats: true) { [weak self] _ in
                self?.textDocumentProxy.deleteBackward()
            }
        }
    }

    private func stopDeleting() {
        deleteTimer?.invalidate()
        deleteTimer = nil
    }
}

extension KeyboardViewController: KeyCanvasViewDelegate {
    func canvasStrokeBegan(at time: TimeInterval) {
        conversion.keepGoing()
        session.begin(at: time)
    }

    func canvasStrokeMoved(to points: [(x: Double, y: Double, time: TimeInterval)]) {
        for p in points { session.append(x: p.x, y: p.y, at: p.time) }
        refresh()
    }

    func canvasStrokeEnded(type: String, at time: TimeInterval) {
        session.end(type: type, at: time)
        requestReading()
    }

    func canvasPressed(_ key: FunctionKey) {
        guard key == .delete else { return }
        if session.hasPieces { undoLast() } else { startDeleting() }
    }

    func canvasReleased(_ key: FunctionKey) {
        switch key {
        case .delete: stopDeleting()
        case .enter: if session.hasPieces { confirm() } else { textDocumentProxy.insertText("\n") }
        case .space:
            if !session.hasPieces {
                textDocumentProxy.insertText(" ")
            } else if !conversion.candidates.isEmpty {
                conversion.selectNext()
                select(conversion.selected)
            }
        case .globe: advanceToNextInputMode()
        case .chevron: toggleMode(to: .full)
        case .shift, .numbers: break                                               // 見た目だけ（Web の収集画面と同じ）
        }
    }
}
