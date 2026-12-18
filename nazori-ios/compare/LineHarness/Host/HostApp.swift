import SwiftUI
import UIKit

/// iOS 標準のキーボードに線を入れて、読みを取り出すための、測定用のアプリ。
/// ふつうは入力欄だけを出す。CALIBRATE=1 のときは、届いたタッチの座標と時刻をそのまま書き出す（線が正しく再生されているかの確かめ用）。
@main
struct HostApp: App {
    var body: some Scene {
        WindowGroup { Screen().ignoresSafeArea() }
    }
}

struct Screen: UIViewControllerRepresentable {
    func makeUIViewController(context: Context) -> UIViewController {
        ProcessInfo.processInfo.environment["CALIBRATE"] == "1" ? CalibrationViewController() : InputViewController()
    }

    func updateUIViewController(_ controller: UIViewController, context: Context) {}
}

final class InputViewController: UIViewController {
    private let text = UITextView()
    private let clear = UIButton(type: .system)
    /// 1 件ごとに、線の前に入れておく文章（文脈の影響を見るため。ふつうは空）。
    private var prefixes: [String] = {
        let json = ProcessInfo.processInfo.environment["PREFIXES"] ?? "[]"
        return (try? JSONDecoder().decode([String].self, from: Data(json.utf8))) ?? []
    }()

    override func viewDidLoad() {
        super.viewDidLoad()
        view.backgroundColor = .systemBackground
        text.accessibilityIdentifier = "text"
        text.font = .systemFont(ofSize: 20)
        text.frame = CGRect(x: 16, y: 70, width: 408, height: 260)
        text.backgroundColor = .secondarySystemBackground
        clear.setTitle("消す", for: .normal)
        clear.accessibilityIdentifier = "clear"
        clear.frame = CGRect(x: 16, y: 345, width: 120, height: 44)
        clear.addAction(UIAction { [weak self] _ in self?.reset() }, for: .touchUpInside)
        view.addSubview(text)
        view.addSubview(clear)
    }

    override func viewDidAppear(_ animated: Bool) {
        super.viewDidAppear(animated)
        text.becomeFirstResponder()
    }

    /// 確定せずに捨てる（キーボードに「選んだ」と覚えさせないため）。前の文の続きとして読まれないように、欄も次の件の文章だけにする。
    private func reset() {
        text.text = ""                       // 先に消す（閉じると、未確定の文字が確定してしまうことがあるため）
        text.resignFirstResponder()
        text.text = prefixes.isEmpty ? "" : prefixes.removeFirst()
        text.becomeFirstResponder()
        text.selectedRange = NSRange(location: (text.text as NSString).length, length: 0)
    }
}

final class CalibrationViewController: UIViewController {
    override func loadView() { view = CalibrationView() }
}

final class CalibrationView: UIView {
    private var strokes: [[[Double]]] = []

    override init(frame: CGRect) {
        super.init(frame: frame)
        backgroundColor = .systemTeal
        isMultipleTouchEnabled = true
        accessibilityIdentifier = "calibration"
    }

    @available(*, unavailable)
    required init?(coder: NSCoder) { fatalError() }

    override func touchesBegan(_ touches: Set<UITouch>, with event: UIEvent?) {
        strokes.append([])
        add(touches, event)
    }

    override func touchesMoved(_ touches: Set<UITouch>, with event: UIEvent?) { add(touches, event) }

    override func touchesEnded(_ touches: Set<UITouch>, with event: UIEvent?) {
        add(touches, event)
        let url = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0].appendingPathComponent("touches.json")
        try? JSONSerialization.data(withJSONObject: strokes).write(to: url)
    }

    private func add(_ touches: Set<UITouch>, _ event: UIEvent?) {
        guard let touch = touches.first else { return }
        for t in event?.coalescedTouches(for: touch) ?? [touch] {
            let p = t.location(in: nil)
            strokes[strokes.count - 1].append([p.x, p.y, t.timestamp])
        }
    }
}
