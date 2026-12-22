import SwiftUI

@main
struct NazoriInputApp: App {
    var body: some Scene {
        WindowGroup {
            if ProcessInfo.processInfo.arguments.contains("--measureCorrection") {
                NavigationStack { CorrectionStudyView() }
            } else {
                SetupView()
                #if DEBUG
                .onAppear { Bench.runIfAsked() }
                #endif
            }
        }
    }
}
