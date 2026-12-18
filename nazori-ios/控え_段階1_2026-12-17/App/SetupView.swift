import SwiftUI
import UIKit

/// 入れ物のアプリの画面。キーボードを有効にする手順と、試し書きの欄だけ。
struct SetupView: View {
    @State private var text = ""
    @Environment(\.openURL) private var openURL

    var body: some View {
        NavigationStack {
            Form {
                Section("使えるようにする") {
                    Label("設定の「一般」→「キーボード」→「キーボード」を開く", systemImage: "1.circle")
                    Label("「新しいキーボードを追加」で「なぞり文入力」を選ぶ", systemImage: "2.circle")
                    Label("文字を打つ所で、地球儀のキーを長押しして「なぞり文入力」を選ぶ", systemImage: "3.circle")
                    Button("設定を開く") {
                        if let url = URL(string: UIApplication.openSettingsURLString) { openURL(url) }
                    }
                }
                Section {
                    TextField("ここをタップして、なぞってみる", text: $text, axis: .vertical)
                        .lineLimit(4...8)
                    Button("消す", role: .destructive) { text = "" }
                        .disabled(text.isEmpty)
                } header: {
                    Text("試し書き")
                } footer: {
                    Text("まだ読み取りのモデルは入っていません。確定すると、線が通ったキーの並びが、そのまま入ります。")
                }
                Section("なぞった内容の扱い") {
                    Text("フルアクセスは求めません。なぞった線も文字も、外へ送らず、iPhone にも保存しません。")
                        .font(.callout)
                }
            }
            .navigationTitle("なぞり文入力")
            .scrollDismissesKeyboard(.interactively)
        }
    }
}
