import SwiftUI
import UIKit

/// 入れ物のアプリの画面。キーボードを有効にする手順と、試し書きの欄だけ。
struct SetupView: View {
    @State private var text = ""
    @State private var connection = Connection.unknown
    @Environment(\.openURL) private var openURL

    private enum Connection: Equatable {
        case unknown, checking, connected, failed(String)
    }

    var body: some View {
        NavigationStack {
            Form {
                Section("使えるようにする") {
                    Label("設定の「一般」→「キーボード」→「キーボード」を開く", systemImage: "1.circle")
                    Label("「新しいキーボードを追加」で「なぞり文入力」を選ぶ", systemImage: "2.circle")
                    Label("一覧の「なぞり文入力」をもう一度開き、「フルアクセスを許可」を入れる", systemImage: "3.circle")
                    Label("文字を打つ所で、地球儀のキーを長押しして「なぞり文入力」を選ぶ", systemImage: "4.circle")
                    Button("設定を開く") {
                        if let url = URL(string: UIApplication.openSettingsURLString) { openURL(url) }
                    }
                }
                Section {
                    Button("接続を試す") { check() }
                        .disabled(connection == .checking)
                    switch connection {
                    case .unknown: EmptyView()
                    case .checking: ProgressView()
                    case .connected: Label("つながりました", systemImage: "checkmark.circle").foregroundStyle(.green)
                    case .failed(let reason): Label(reason, systemImage: "exclamationmark.triangle").foregroundStyle(.red)
                    }
                } header: {
                    Text("Mac との接続")
                } footer: {
                    Text("Mac でサーバーを動かし、同じ Wi-Fi につないでから押します。「ローカルネットワーク」の許可を聞かれたら、許可してください。")
                }
                Section {
                    TextField("ここをタップして、なぞってみる", text: $text, axis: .vertical)
                        .lineLimit(4...8)
                    Button("消す", role: .destructive) { text = "" }
                        .disabled(text.isEmpty)
                } header: {
                    Text("試し書き")
                } footer: {
                    Text("ローマ字でなぞります。指を離すたびに、そこまでの線から文を読み直します。")
                }
                Section("なぞった内容の扱い") {
                    Text("なぞった線だけを、あなたの Mac に送ります。打った文字は送りません。線も読み取った文も、Mac にも iPhone にも保存しません。フルアクセスは、Mac と通信するためだけに使います。")
                        .font(.callout)
                }
            }
            .navigationTitle("なぞり文入力")
            .scrollDismissesKeyboard(.interactively)
        }
    }

    /// つながるかを確かめる。iOS の「ローカルネットワーク」の許可の画面も、ここで出る（キーボードからは出せない）。
    private func check() {
        connection = .checking
        Task {
            let problem = await ReaderClient().ping()
            connection = problem.map { .failed($0.message) } ?? .connected
        }
    }
}
