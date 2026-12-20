import UIKit

/// キーの上に並ぶ候補。文字だけを左から並べ、右端の ⌄ で一覧を広げる（寸法は iOS 27 の標準のキーボードから測った）。
final class CandidateBar: UIView {
    static let height: CGFloat = 48
    static let expandWidth: CGFloat = 45

    var onSelect: ((Int) -> Void)?
    var onCorrect: (() -> Void)?
    var onToggleList: (() -> Void)?
    var onInspect: (() -> Void)?

    private static let centerY: CGFloat = 26.7
    private static let rowHeight: CGFloat = 42
    private static let font = UIFont.systemFont(ofSize: 18.3)

    private let scroll = UIScrollView()
    private let row = UIStackView()
    private let message = UILabel()
    private let separator = UIView()
    private let correct = UIButton(type: .system)
    private lazy var correctionWidth = correct.widthAnchor.constraint(equalToConstant: 0)
    private let expand = UIButton(type: .system)
    private var shown: (items: [String], chosen: Int?) = ([], nil)

    override init(frame: CGRect) {
        super.init(frame: frame)
        backgroundColor = Palette.touchable

        scroll.showsHorizontalScrollIndicator = false
        if #available(iOS 26.0, *) {                 // 端をぼかす効果は、低い帯では文字全体にかかって読めなくなる
            for edge in [scroll.topEdgeEffect, scroll.bottomEdgeEffect, scroll.leftEdgeEffect, scroll.rightEdgeEffect] { edge.isHidden = true }
        }
        message.font = .systemFont(ofSize: 15)
        message.textColor = Palette.problem
        message.adjustsFontSizeToFitWidth = true
        message.minimumScaleFactor = 0.7
        separator.backgroundColor = Palette.separator
        correct.titleLabel?.font = .systemFont(ofSize: 16, weight: .medium)
        correct.isHidden = true
        correct.addAction(UIAction { [weak self] _ in self?.onCorrect?() }, for: .touchUpInside)
        expand.tintColor = Palette.label
        expand.addAction(UIAction { [weak self] _ in self?.onToggleList?() }, for: .touchUpInside)
        expand.addGestureRecognizer(UILongPressGestureRecognizer(target: self, action: #selector(expandHeld)))
        setExpanded(false)

        for v in [scroll, message, correct, separator, expand] {
            v.translatesAutoresizingMaskIntoConstraints = false
            addSubview(v)
        }
        row.translatesAutoresizingMaskIntoConstraints = false
        scroll.addSubview(row)
        NSLayoutConstraint.activate([
            scroll.leadingAnchor.constraint(equalTo: leadingAnchor),
            scroll.trailingAnchor.constraint(equalTo: correct.leadingAnchor),
            correct.trailingAnchor.constraint(equalTo: separator.leadingAnchor),
            correct.centerYAnchor.constraint(equalTo: scroll.centerYAnchor),
            correct.heightAnchor.constraint(equalToConstant: 44),
            correctionWidth,
            scroll.centerYAnchor.constraint(equalTo: topAnchor, constant: Self.centerY),
            scroll.heightAnchor.constraint(equalToConstant: Self.rowHeight),
            row.leadingAnchor.constraint(equalTo: scroll.contentLayoutGuide.leadingAnchor),
            row.trailingAnchor.constraint(equalTo: scroll.contentLayoutGuide.trailingAnchor),
            row.topAnchor.constraint(equalTo: scroll.contentLayoutGuide.topAnchor),
            row.bottomAnchor.constraint(equalTo: scroll.contentLayoutGuide.bottomAnchor),
            row.heightAnchor.constraint(equalTo: scroll.frameLayoutGuide.heightAnchor),
            message.leadingAnchor.constraint(equalTo: leadingAnchor, constant: 14),
            message.trailingAnchor.constraint(equalTo: trailingAnchor, constant: -14),
            message.centerYAnchor.constraint(equalTo: scroll.centerYAnchor),
            separator.widthAnchor.constraint(equalToConstant: 1),
            separator.heightAnchor.constraint(equalToConstant: 34),
            separator.trailingAnchor.constraint(equalTo: trailingAnchor, constant: -Self.expandWidth),
            separator.centerYAnchor.constraint(equalTo: scroll.centerYAnchor),
            expand.leadingAnchor.constraint(equalTo: separator.trailingAnchor),
            expand.trailingAnchor.constraint(equalTo: trailingAnchor),
            expand.centerYAnchor.constraint(equalTo: scroll.centerYAnchor),
            expand.heightAnchor.constraint(equalToConstant: Self.rowHeight),
        ])
        show([], chosen: nil)
    }

    @available(*, unavailable)
    required init?(coder: NSCoder) { fatalError("init(coder:) は使わない") }

    /// chosen：空白のキーで選んでいる候補。
    func show(_ items: [String], chosen: Int?, correctionTitle: String? = nil) {
        correct.setTitle(correctionTitle, for: .normal)
        correct.accessibilityLabel = correctionTitle == "戻す" ? "訂正を元に戻す" : "文の一部を直す"
        correct.isHidden = correctionTitle == nil
        correctionWidth.constant = correctionTitle == nil ? 0 : 56
        message.isHidden = true
        scroll.isHidden = false
        separator.isHidden = items.isEmpty
        expand.isHidden = items.isEmpty
        guard items != shown.items || chosen != shown.chosen else { return }      // なぞっている間は何度も呼ばれる
        if items != shown.items {
            row.arrangedSubviews.forEach { $0.removeFromSuperview() }
            items.enumerated().forEach { row.addArrangedSubview(button($1, index: $0)) }
            scroll.contentOffset = .zero
        }
        shown = (items, chosen)
        for (i, v) in row.arrangedSubviews.enumerated() {
            let b = v as! UIButton
            b.configuration?.background.backgroundColor = i == chosen ? Palette.chosen : .clear
            b.accessibilityTraits = i == chosen ? [.button, .selected] : .button
        }
        if let chosen {
            layoutIfNeeded()
            scroll.scrollRectToVisible(row.arrangedSubviews[chosen].frame, animated: true)
        }
    }

    func show(problem: String) {
        shown = ([], nil)
        row.arrangedSubviews.forEach { $0.removeFromSuperview() }
        message.text = problem
        message.isHidden = false
        for v in [scroll, correct, separator, expand] { v.isHidden = true }
    }

    /// 一覧を広げている間は、帯の候補を隠す（一覧の 1 段目と重なるため）。
    func setExpanded(_ isExpanded: Bool) {
        row.alpha = isExpanded ? 0 : 1
        correct.alpha = isExpanded ? 0 : 1
        separator.alpha = isExpanded ? 0 : 1
        expand.setImage(UIImage(systemName: isExpanded ? "chevron.up" : "chevron.down", withConfiguration: UIImage.SymbolConfiguration(pointSize: 15, weight: .regular)), for: .normal)
        expand.accessibilityLabel = isExpanded ? "候補の一覧を閉じる" : "候補の一覧を広げる"
    }

    private func button(_ text: String, index: Int) -> UIButton {
        let b = UIButton(type: .system)
        var c = UIButton.Configuration.plain()
        c.attributedTitle = AttributedString(text, attributes: AttributeContainer([.font: Self.font]))
        c.titleLineBreakMode = .byClipping
        c.baseForegroundColor = Palette.label
        c.contentInsets = .init(top: 0, leading: 11, bottom: 0, trailing: 11)
        c.background.cornerRadius = 9
        c.background.backgroundInsets = .init(top: 2.5, leading: 6, bottom: 2.5, trailing: 6)
        b.configuration = c
        b.setContentCompressionResistancePriority(.required, for: .horizontal)
        b.addAction(UIAction { [weak self] _ in self?.onSelect?(index) }, for: .touchUpInside)
        return b
    }

    @objc private func expandHeld(_ g: UILongPressGestureRecognizer) {
        if g.state == .began { onInspect?() }
    }
}
