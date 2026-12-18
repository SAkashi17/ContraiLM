// iOS 標準のキーボードに線が入ったあとの、入力欄の文字と候補の列を読み取る。線そのものは、Mac 側の linesend が送る。
#import <XCTest/XCTest.h>

@interface LineTests : XCTestCase
@end

@implementation LineTests

- (void)setUp { self.continueAfterFailure = YES; }

static NSString *Env(NSString *key) { return NSProcessInfo.processInfo.environment[key]; }

static id ReadJSON(NSString *path) {
    NSData *d = [NSData dataWithContentsOfFile:path];
    return d ? [NSJSONSerialization JSONObjectWithData:d options:0 error:nil] : nil;
}

- (void)testInspect {                                  // キーの位置と、候補の列の作りを見る
    XCUIApplication *app = [XCUIApplication new];
    [app launch];
    [app.textViews[@"text"] waitForExistenceWithTimeout:10];
    [NSThread sleepForTimeInterval:3];
    NSMutableDictionary *keys = [NSMutableDictionary dictionary];
    for (NSString *k in [@"q w e r t y u i o p a s d f g h j k l z x c v b n m ー - −" componentsSeparatedByString:@" "]) {
        XCUIElement *e = app.keyboards.keys[k];
        if (e.exists) keys[k] = @[@(CGRectGetMidX(e.frame)), @(CGRectGetMidY(e.frame)), @(e.frame.size.width), @(e.frame.size.height)];
    }
    NSString *out = Env(@"OUT");
    [[NSJSONSerialization dataWithJSONObject:keys options:NSJSONWritingPrettyPrinted error:nil] writeToFile:[out stringByAppendingString:@".keys.json"] atomically:YES];
    [app.debugDescription writeToFile:[out stringByAppendingString:@".tree.txt"] atomically:YES encoding:NSUTF8StringEncoding error:nil];
}

/// 候補の列（または一覧）のセルを、上から下・左から右の順に読む。
static NSArray *Candidates(XCUIElementQuery *lists) {
    NSMutableArray *found = [NSMutableArray array];
    for (XCUIElement *list in lists.allElementsBoundByIndex)
        for (XCUIElement *cell in list.cells.allElementsBoundByIndex) { if (cell.identifier.length) [found addObject:@[@(round(cell.frame.origin.y / 8)), @(cell.frame.origin.x), cell.identifier]]; }
    [found sortUsingComparator:^(NSArray *a, NSArray *b) { NSComparisonResult r = [a[0] compare:b[0]]; return r ?: [a[1] compare:b[1]]; }];
    NSMutableArray *names = [NSMutableArray array];
    for (NSArray *a in found) [names addObject:a[2]];
    return names;
}

/// LINES の件数だけ、「消す → 準備ができたと知らせる → 線が送られるのを待つ → 文字と候補を読む」をくり返す。線は linesend が送る。
- (void)testRead {
    NSString *dir = Env(@"OUT");
    NSFileManager *fm = NSFileManager.defaultManager;
    NSArray *items = ReadJSON(Env(@"LINES"));
    NSUInteger n = items.count;
    NSMutableArray *prefixes = [NSMutableArray array];
    for (NSDictionary *it in items) [prefixes addObject:it[@"prefix"] ?: @""];
    XCUIApplication *app = [XCUIApplication new];
    app.launchEnvironment = @{@"PREFIXES": [[NSString alloc] initWithData:[NSJSONSerialization dataWithJSONObject:prefixes options:0 error:nil] encoding:NSUTF8StringEncoding]};
    [app launch];
    XCUIElement *text = app.textViews[@"text"], *clear = app.buttons[@"clear"], *keyQ = app.keyboards.keys[@"q"];
    XCTAssertTrue([keyQ waitForExistenceWithTimeout:30], @"ローマ字のキーボードが出ない");
    [NSThread sleepForTimeInterval:2];
    NSFileHandle *out = [NSFileHandle fileHandleForWritingAtPath:[dir stringByAppendingPathComponent:@"read.jsonl"]];
    for (NSUInteger i = 0; i < n; i++) { @autoreleasepool {
        [clear tap];
        [keyQ waitForExistenceWithTimeout:10];
        [NSThread sleepForTimeInterval:0.8];
        NSString *before = (NSString *)text.value ?: @"";
        NSString *sent = [dir stringByAppendingPathComponent:[NSString stringWithFormat:@"sent_%lu", i]];
        [fm createFileAtPath:[dir stringByAppendingPathComponent:[NSString stringWithFormat:@"ready_%lu", i]] contents:nil attributes:nil];
        for (int k = 0; ![fm fileExistsAtPath:sent] && k < 6000; k++) [NSThread sleepForTimeInterval:0.02];
        // 読みは、線が終わってから少し遅れて変わることがあるので、同じ値が続くまで待つ
        [NSThread sleepForTimeInterval:0.8];
        NSString *last = nil; NSArray *cands = @[]; int same = 0, polls = 0;
        NSDate *t0 = NSDate.date;
        while (same < 2 && polls < 25) {
            NSString *now = (NSString *)text.value ?: @"";
            NSArray *c = Candidates(app.collectionViews);
            same = ([now isEqualToString:last] && [c isEqual:cands]) ? same + 1 : 0;
            last = now; cands = c; polls++;
            [NSThread sleepForTimeInterval:0.3];
        }
        // expand がある件は、「ほかの候補」を開いて、見えている列より多くの候補も読む
        NSArray *more = @[];
        XCUIElement *open = app.buttons[@"ほかの候補"];
        if ([items[i][@"expand"] boolValue] && open.exists) {
            [open tap];
            [NSThread sleepForTimeInterval:0.7];
            more = Candidates(app.collectionViews);
        }
        NSDictionary *row = @{@"id": items[i][@"id"], @"sent": @([fm fileExistsAtPath:sent]), @"more": more, @"i": @(i), @"before": before, @"text": last, @"cands": cands, @"stable": @(same >= 2), @"wait_s": @(-t0.timeIntervalSinceNow), @"keyboard": @(keyQ.exists)};
        NSMutableData *d = [[NSJSONSerialization dataWithJSONObject:row options:0 error:nil] mutableCopy];
        [d appendBytes:"\n" length:1];
        [out writeData:d];
    } }
    [out closeFile];
}

@end
