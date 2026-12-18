import UIKit

/// キーの上の帯。左にキーボードの形を変えるボタン、まん中に案内または文の候補、右に「確定」。
final class TopBarView: UIView {
    static let height: CGFloat = 48

    enum Content: Equatable {
        case message(String, isProblem: Bool = false)
        /// 文の候補（横に動かせる）。
        case candidates([String], selected: Int)
    }

    var onSelect: ((Int) -> Void)?
    var onConfirm: (() -> Void)?
    var onToggleMode: (() -> Void)?
    var onMessageLongPress: (() -> Void)?

    private let modeButton = UIButton(type: .system)
    private let spinner = UIActivityIndicatorView(style: .medium)
    private let message = UILabel()
    private let scroll = UIScrollView()
    private let chips = UIStackView()
    private let confirmButton = UIButton(type: .system)
    private var content: Content?

    override init(frame: CGRect) {
        super.init(frame: frame)
        backgroundColor = Palette.background

        modeButton.configuration = .plain()
        modeButton.configuration?.baseForegroundColor = Palette.faint
        modeButton.configuration?.contentInsets = .zero
        modeButton.accessibilityLabel = "キーボードの形を変える"
        modeButton.addAction(UIAction { [weak self] _ in self?.onToggleMode?() }, for: .touchUpInside)

        spinner.color = Palette.faint
        spinner.hidesWhenStopped = true

        message.font = .systemFont(ofSize: 15)
        message.adjustsFontSizeToFitWidth = true
        message.minimumScaleFactor = 0.75
        message.isUserInteractionEnabled = true
        message.addGestureRecognizer(UILongPressGestureRecognizer(target: self, action: #selector(messageHeld)))

        scroll.showsHorizontalScrollIndicator = false
        if #available(iOS 26.0, *) {                 // 端をぼかす効果は、低い帯では文字全体にかかって読めなくなる
            for edge in [scroll.topEdgeEffect, scroll.bottomEdgeEffect, scroll.leftEdgeEffect, scroll.rightEdgeEffect] { edge.isHidden = true }
        }
        chips.spacing = 4
        chips.translatesAutoresizingMaskIntoConstraints = false
        scroll.addSubview(chips)

        confirmButton.configuration = .filled()
        confirmButton.configuration?.baseForegroundColor = Palette.onAccent
        confirmButton.configuration?.baseBackgroundColor = Palette.accent
        confirmButton.configuration?.contentInsets = .init(top: 0, leading: 14, bottom: 0, trailing: 14)
        confirmButton.configuration?.attributedTitle = Self.title("確定", weight: .semibold)
        confirmButton.addAction(UIAction { [weak self] _ in self?.onConfirm?() }, for: .touchUpInside)
        confirmButton.setContentCompressionResistancePriority(.required, for: .horizontal)
        confirmButton.setContentHuggingPriority(.required, for: .horizontal)

        let row = UIStackView(arrangedSubviews: [modeButton, spinner, message, scroll, confirmButton])
        row.spacing = 6
        row.alignment = .center
        row.translatesAutoresizingMaskIntoConstraints = false
        addSubview(row)
        message.setContentCompressionResistancePriority(.defaultLow, for: .horizontal)
        message.setContentHuggingPriority(.defaultLow, for: .horizontal)
        NSLayoutConstraint.activate([
            modeButton.widthAnchor.constraint(equalToConstant: 40),
            modeButton.heightAnchor.constraint(equalToConstant: 44),
            confirmButton.heightAnchor.constraint(equalToConstant: 36),
            scroll.heightAnchor.constraint(equalToConstant: 44),
            chips.leadingAnchor.constraint(equalTo: scroll.contentLayoutGuide.leadingAnchor),
            chips.trailingAnchor.constraint(equalTo: scroll.contentLayoutGuide.trailingAnchor),
            chips.topAnchor.constraint(equalTo: scroll.contentLayoutGuide.topAnchor),
            chips.bottomAnchor.constraint(equalTo: scroll.contentLayoutGuide.bottomAnchor),
            chips.heightAnchor.constraint(equalTo: scroll.frameLayoutGuide.heightAnchor),
            row.leadingAnchor.constraint(equalTo: leadingAnchor, constant: 8),
            row.trailingAnchor.constraint(equalTo: trailingAnchor, constant: -8),
            row.topAnchor.constraint(equalTo: topAnchor),
            row.bottomAnchor.constraint(equalTo: bottomAnchor),
        ])
    }

    @available(*, unavailable)
    required init?(coder: NSCoder) { fatalError("init(coder:) は使わない") }

    /// canConfirm：確定を待っている線があるか。isWaiting：Mac の返事を待っているか。
    func update(_ content: Content, mode: KeyboardMode, isWaiting: Bool, canConfirm: Bool) {
        let symbol = switch mode {
        case .full: "keyboard"
        case .right: "keyboard.onehanded.right"
        case .left: "keyboard.onehanded.left"
        }
        modeButton.configuration?.image = UIImage(systemName: symbol)
        confirmButton.isHidden = !canConfirm
        if isWaiting { spinner.startAnimating() } else { spinner.stopAnimating() }
        guard content != self.content else { return }       // なぞっている間は何度も呼ばれるので、変わったときだけ作り直す
        self.content = content
        switch content {
        case .message(let text, let isProblem):
            message.text = text
            message.textColor = isProblem ? Palette.traceEnd : Palette.faint
            message.isHidden = false
            scroll.isHidden = true
        case .candidates(let texts, let selected):
            message.isHidden = true
            scroll.isHidden = false
            showChips(texts, selected: selected)
        }
    }

    private func showChips(_ texts: [String], selected: Int) {
        chips.arrangedSubviews.forEach { $0.removeFromSuperview() }
        for (i, text) in texts.enumerated() {
            let chip = UIButton(type: .system)
            var config = UIButton.Configuration.plain()
            config.attributedTitle = Self.title(text, size: 17, weight: i == selected ? .semibold : .regular)
            config.baseForegroundColor = Palette.label
            config.contentInsets = .init(top: 0, leading: 10, bottom: 0, trailing: 10)
            config.background.backgroundColor = i == selected ? Palette.key : .clear
            config.background.cornerRadius = 8
            config.background.backgroundInsets = .init(top: 4, leading: 0, bottom: 4, trailing: 0)
            chip.configuration = config
            chip.accessibilityTraits = i == selected ? [.button, .selected] : .button
            chip.addAction(UIAction { [weak self] _ in self?.onSelect?(i) }, for: .touchUpInside)
            chips.addArrangedSubview(chip)
        }
        layoutIfNeeded()
        if texts.indices.contains(selected) {
            // 選んだ候補の頭から見せる（長い文は、帯に入りきらない）
            let x = min(chips.arrangedSubviews[selected].frame.minX, max(0, scroll.contentSize.width - scroll.bounds.width))
            scroll.setContentOffset(CGPoint(x: x, y: 0), animated: false)
        }
    }

    @objc private func messageHeld(_ g: UILongPressGestureRecognizer) {
        if g.state == .began { onMessageLongPress?() }
    }

    private static func title(_ text: String, size: CGFloat = 15, weight: UIFont.Weight) -> AttributedString {
        AttributedString(text, attributes: AttributeContainer([.font: UIFont.systemFont(ofSize: size, weight: weight)]))
    }
}
