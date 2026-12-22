import SwiftUI
import UIKit

/// キーボードを有効にする手順、試し書きと部分訂正の練習。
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
                    TextField("ここをタップして、なぞるか打ってみる", text: $text, axis: .vertical)
                        .lineLimit(4...8)
                    Button("消す", role: .destructive) { text = "" }
                        .disabled(text.isEmpty)
                    NavigationLink("通常操作と部分訂正を比較") { CorrectionStudyView() }
                    NavigationLink("「直す」を例文で試す") { CorrectionPractice() }
                } header: {
                    Text("試し書き")
                } footer: {
                    Text("ローマ字でなぞります。指を離すたびに、そこまでの線から文を読み直します。キーを 1 つずつ押せば、ふつうのローマ字入力になります。空白のキーで変換、改行のキーで決定です。「123」か顔のキーを長押しすると、キーボードを左右に寄せられます。")
                }
                Section("なぞった内容の扱い") {
                    Text("読み取りは、すべて iPhone の中で行います。通信はせず、フルアクセスも求めません。なぞった線も文も保存しません。")
                        .font(.callout)
                }
            }
            .navigationTitle("なぞり文入力")
            .scrollDismissesKeyboard(.interactively)
        }
    }
}
