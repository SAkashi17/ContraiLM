enum ReaderError: Error, Equatable {
    case cannotLoad             // モデルのファイルを読み込めない
    case tooLong
    case outdated               // もっと新しい線が来たので、計算をやめた

    var message: String {
        switch self {
        case .cannotLoad: "読み取りのモデルを読み込めませんでした"
        case .tooLong: "文が長すぎます。ここまでで区切ってなぞってください"
        case .outdated: ""
        }
    }
}
