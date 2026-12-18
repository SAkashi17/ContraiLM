import UIKit

/// キーの上の帯。左に今の状態、右に「最後の 1 本を消す」「確定」。
/// モデルを入れる段では、状態の所が変換の候補の列になる。
final class TopBarView: UIView {
    static let height: CGFloat = 48

    var onUndo: (() -> Void)?
    var onConfirm: (() -> Void)?
    var onToggleMode: (() -> Void)?
    var onStatusLongPress: (() -> Void)?

    private let modeButton = UIButton(type: .system)
    private let count = UILabel()
    private let status = UILabel()
    private let undoButton = UIButton(type: .system)
    private let confirmButton = UIButton(type: .system)

    override init(frame: CGRect) {
        super.init(frame: frame)
        backgroundColor = Palette.background

        count.font = .monospacedDigitSystemFont(ofSize: 15, weight: .semibold)
        count.textColor = Palette.label
        status.font = .systemFont(ofSize: 15)
        status.lineBreakMode = .byTruncatingHead          // 長くなったら、新しい方（右）を見せる
        status.isUserInteractionEnabled = true
        status.addGestureRecognizer(UILongPressGestureRecognizer(target: self, action: #selector(statusHeld)))

        modeButton.configuration = .plain()
        modeButton.configuration?.baseForegroundColor = Palette.faint
        modeButton.configuration?.contentInsets = .zero
        modeButton.addAction(UIAction { [weak self] _ in self?.onToggleMode?() }, for: .touchUpInside)

        undoButton.configuration = .gray()
        undoButton.configuration?.baseForegroundColor = Palette.label
        undoButton.configuration?.baseBackgroundColor = Palette.key
        undoButton.configuration?.contentInsets = .init(top: 0, leading: 10, bottom: 0, trailing: 10)
        undoButton.configuration?.attributedTitle = Self.title("最後の 1 本を消す", weight: .regular)
        undoButton.addAction(UIAction { [weak self] _ in self?.onUndo?() }, for: .touchUpInside)

        confirmButton.configuration = .filled()
        confirmButton.configuration?.baseForegroundColor = Palette.onAccent
        confirmButton.configuration?.baseBackgroundColor = Palette.accent
        confirmButton.configuration?.contentInsets = .init(top: 0, leading: 16, bottom: 0, trailing: 16)
        confirmButton.configuration?.attributedTitle = Self.title("確定", weight: .semibold)
        confirmButton.addAction(UIAction { [weak self] _ in self?.onConfirm?() }, for: .touchUpInside)

        let stack = UIStackView(arrangedSubviews: [modeButton, count, status, undoButton, confirmButton])
        stack.spacing = 8
        stack.alignment = .center
        stack.translatesAutoresizingMaskIntoConstraints = false
        addSubview(stack)
        for button in [undoButton, confirmButton] {
            button.setContentCompressionResistancePriority(.required, for: .horizontal)
            button.setContentHuggingPriority(.required, for: .horizontal)
            button.heightAnchor.constraint(equalToConstant: 36).isActive = true
        }
        count.setContentCompressionResistancePriority(.required, for: .horizontal)
        count.setContentHuggingPriority(.required, for: .horizontal)
        status.setContentCompressionResistancePriority(.defaultLow, for: .horizontal)
        status.setContentHuggingPriority(.defaultLow, for: .horizontal)
        NSLayoutConstraint.activate([
            modeButton.widthAnchor.constraint(equalToConstant: 40),
            modeButton.heightAnchor.constraint(equalToConstant: 44),
            stack.leadingAnchor.constraint(equalTo: leadingAnchor, constant: 8),
            stack.trailingAnchor.constraint(equalTo: trailingAnchor, constant: -8),
            stack.topAnchor.constraint(equalTo: topAnchor),
            stack.bottomAnchor.constraint(equalTo: bottomAnchor),
        ])
    }

    @available(*, unavailable)
    required init?(coder: NSCoder) { fatalError("init(coder:) は使わない") }

    /// pieces：たまった線の数。tracing：今なぞっている最中か。
    func update(pieces: Int, preview: String, tracing: Bool, mode: KeyboardMode) {
        let pending = pieces > 0
        undoButton.isHidden = !pending
        confirmButton.isHidden = !pending
        undoButton.isEnabled = !tracing
        confirmButton.isEnabled = !tracing
        count.isHidden = !pending
        count.text = "\(pieces) 本"
        if pending || tracing {
            status.textColor = Palette.faint
            status.text = preview
        } else {
            show(message: "なぞって入力（指を離しても続けられます）")
        }
        let symbol = switch mode {
        case .full: "keyboard"
        case .right: "keyboard.onehanded.right"
        case .left: "keyboard.onehanded.left"
        }
        modeButton.configuration?.image = UIImage(systemName: symbol)
        modeButton.accessibilityLabel = "キーボードの形を変える"
    }

    func show(message: String) {
        status.textColor = Palette.faint
        status.text = message
    }

    @objc private func statusHeld(_ g: UILongPressGestureRecognizer) {
        if g.state == .began { onStatusLongPress?() }
    }

    private static func title(_ text: String, weight: UIFont.Weight) -> AttributedString {
        AttributedString(text, attributes: AttributeContainer([.font: UIFont.systemFont(ofSize: 15, weight: weight)]))
    }
}
