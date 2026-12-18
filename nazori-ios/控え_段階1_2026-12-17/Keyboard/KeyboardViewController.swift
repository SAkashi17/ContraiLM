import UIKit

/// なぞり入力のキーボード。線をためて、「確定」で文字を入力欄に入れる。
///
/// 今はモデルがないので、確定すると、線が通ったキーの並び（PlaceholderText）をそのまま入れる。
/// モデルを入れる段では、`recognize` の中身を差し替える。
final class KeyboardViewController: UIInputViewController {
    private let bar = TopBarView()
    private let canvas = KeyCanvasView()
    private var session = StrokeSession()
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
        bar.onUndo = { [weak self] in self?.undoLast() }
        bar.onConfirm = { [weak self] in self?.confirm() }
        bar.onToggleMode = { [weak self] in self?.toggleMode() }
        #if DEBUG
        bar.onStatusLongPress = { [weak self] in self?.bar.show(message: MemoryReport.text()) }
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
        session = StrokeSession()                    // 別の入力欄に移ったとき、前の線を残さない
        refresh()
    }

    // MARK: 入力

    private func undoLast() {
        session.undoLast(at: ProcessInfo.processInfo.systemUptime)
        refresh()
    }

    private func confirm() {
        guard let input = session.confirm(geometry: canvas.geometry, at: ProcessInfo.processInfo.systemUptime) else { return }
        textDocumentProxy.insertText(recognize(input))
        #if DEBUG && targetEnvironment(simulator)
        DebugDump.write(input)
        #endif
        refresh()
    }

    /// 確定した線 → 入れる文字。あとの段で、ここをモデル（端末の中、または Mac のサーバー）に差し替える。
    private func recognize(_ input: ConfirmedInput) -> String {
        PlaceholderText.text(for: input.accepted)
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
        bar.update(pieces: session.pieces.count, preview: PlaceholderText.text(for: session.visible),
                   tracing: session.active != nil, mode: canvas.mode)
    }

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
        session.begin(at: time)
    }

    func canvasStrokeMoved(to points: [(x: Double, y: Double, time: TimeInterval)]) {
        for p in points { session.append(x: p.x, y: p.y, at: p.time) }
        refresh()
    }

    func canvasStrokeEnded(type: String, at time: TimeInterval) {
        session.end(type: type, at: time)
        refresh()
    }

    func canvasPressed(_ key: FunctionKey) {
        guard key == .delete else { return }
        if session.hasPieces { undoLast() } else { startDeleting() }
    }

    func canvasReleased(_ key: FunctionKey) {
        switch key {
        case .delete: stopDeleting()
        case .enter: if session.hasPieces { confirm() } else { textDocumentProxy.insertText("\n") }
        case .space: if !session.hasPieces { textDocumentProxy.insertText(" ") }   // 確定前は、あとの段で「次の候補」にする
        case .globe: advanceToNextInputMode()
        case .chevron: toggleMode(to: .full)
        case .shift, .numbers: break                                               // 見た目だけ（Web の収集画面と同じ）
        }
    }
}
