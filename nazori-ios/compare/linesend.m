// 線（座標と時刻）を、シミュレータの入力の口へ、書かれた時刻どおりに送る。
//   clang -fobjc-arc -framework Foundation -framework CoreGraphics linesend.m -o linesend
//   linesend <UDID> <lines.json> <やりとりのフォルダ> [画面の幅 画面の高さ]
// lines.json：[{"id":…, "strokes":[[[x,y,t],…],…]}]（x・y は画面の pt、t は最初の線を置いてからの秒）
// i 件目は、フォルダに ready_i ができたら送り、送り終えたら sent_i を作る（UI テストと交代で進む）。フォルダが - なら、待たずに続けて送る。
// Xcode に入っている SimulatorKit の非公開の関数を使う（この Mac の中での測定だけに使う）。
#import <CoreGraphics/CoreGraphics.h>
#import <Foundation/Foundation.h>
#import <dlfcn.h>
#import <mach/mach_time.h>
#import <objc/message.h>
#import <pthread/qos.h>

typedef void *(*MouseMessage)(const CGPoint *p0, const CGPoint *p1, int target, int type, CGSize size, int edge);
enum { kDown = 1, kUp = 2, kMove = 6 };

static id gClient;
static MouseMessage gMessage;
static dispatch_queue_t gQueue;
static int gDropped;

static double Now(void) {
    static mach_timebase_info_data_t tb;
    if (!tb.denom) mach_timebase_info(&tb);
    return (double)mach_absolute_time() * tb.numer / tb.denom / 1e9;
}

// 指 1 本の伝言の形（352 バイト。IndigoHIDMessageForMouseNSEvent の中身から確かめた）。同じ中身が 160 バイト後ろにもう 1 つ入っている
enum { kMessageSize = 0x160, kTime = 0x24, kPoint = 0x3c, kCopy = 0xa0 };

static void Post(void *m) {
    ((void (*)(id, SEL, void *, BOOL, id, id))objc_msgSend)(gClient, @selector(sendWithMessage:freeWhenDone:completionQueue:completion:), m, YES, gQueue, nil);
}

static void Send(CGPoint p, int type, CGSize size) {
    static char *move;                                   // 「動く」の伝言の見本
    if (type != kMove || !move) {
        void *m = gMessage(&p, NULL, 0x32, type, size, 0);
        for (int i = 0; !m && i < 400; i++) { usleep(50); m = gMessage(&p, NULL, 0x32, type, size, 0); }
        if (!m) { gDropped++; return; }
        if (type == kMove) { move = malloc(kMessageSize); memcpy(move, m, kMessageSize); }
        Post(m);
        return;
    }
    // 元の関数は、前から 16 ms たっていない「動く」を断る。記録には 16 ms より近い点が数％あるので、見本を写して座標と時刻だけ書き換える
    char *m = malloc(kMessageSize);
    memcpy(m, move, kMessageSize);
    uint64_t now = (uint64_t)(Now() * 1e9);
    double xy[2] = {p.x / size.width, p.y / size.height};
    for (int k = 0; k < 2; k++) { memcpy(m + kTime + k * kCopy, &now, 8); memcpy(m + kPoint + k * kCopy, xy, 16); }
    Post(m);
}

static void WaitUntil(double t) {
    double left = t - Now();
    if (left > 0.002) usleep((useconds_t)((left - 0.0015) * 1e6));
    while (Now() < t) {}
}

int main(int argc, char **argv) {
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);      // ほかの計算に割り込まれて遅れないように
    @autoreleasepool {
        if (argc < 4) { fprintf(stderr, "使い方: linesend <UDID> <lines.json> <フォルダ|-> [幅 高さ]\n"); return 2; }
        dlopen("/Library/Developer/PrivateFrameworks/CoreSimulator.framework/CoreSimulator", RTLD_NOW);
        void *kit = dlopen("/Applications/Xcode.app/Contents/SharedFrameworks/SimulatorKit.framework/SimulatorKit", RTLD_NOW);
        gMessage = kit ? (MouseMessage)dlsym(kit, "IndigoHIDMessageForMouseNSEvent") : NULL;
        if (!gMessage) { fprintf(stderr, "SimulatorKit を使えない\n"); return 1; }
        NSError *error = nil;
        id context = ((id (*)(id, SEL, id, NSError **))objc_msgSend)(NSClassFromString(@"SimServiceContext"), NSSelectorFromString(@"sharedServiceContextForDeveloperDir:error:"),
                                                                   @"/Applications/Xcode.app/Contents/Developer", &error);
        id set = ((id (*)(id, SEL, NSError **))objc_msgSend)(context, NSSelectorFromString(@"defaultDeviceSetWithError:"), &error);
        id device = [(NSDictionary *)[set valueForKey:@"devicesByUDID"] objectForKey:[[NSUUID alloc] initWithUUIDString:@(argv[1])]];
        if (!device) { fprintf(stderr, "シミュレータがない: %s %s\n", argv[1], error.description.UTF8String ?: ""); return 1; }
        gClient = ((id (*)(id, SEL, id, NSError **))objc_msgSend)([NSClassFromString(@"SimulatorKit.SimDeviceLegacyHIDClient") alloc], NSSelectorFromString(@"initWithDevice:error:"), device, &error);
        if (!gClient) { fprintf(stderr, "入力の口を開けない: %s\n", error.description.UTF8String); return 1; }
        gQueue = dispatch_queue_create("send", DISPATCH_QUEUE_SERIAL);
        NSArray *items = [NSJSONSerialization JSONObjectWithData:[NSData dataWithContentsOfFile:@(argv[2])] options:0 error:&error];
        NSString *dir = strcmp(argv[3], "-") ? @(argv[3]) : nil;
        CGSize size = argc > 5 ? CGSizeMake(atof(argv[4]), atof(argv[5])) : CGSizeMake(440, 956);
        NSFileManager *fm = NSFileManager.defaultManager;
        for (NSUInteger i = 0; i < items.count; i++) {
            if (dir) {
                NSString *ready = [dir stringByAppendingPathComponent:[NSString stringWithFormat:@"ready_%lu", i]];
                for (int k = 0; ![fm fileExistsAtPath:ready]; k++) { if (k > 6000) { fprintf(stderr, "%lu 件目の準備を待ちきれない\n", i); return 1; } usleep(20000); }
            }
            gDropped = 0;
            double t0 = Now() + 0.05, late = 0;
            for (NSArray *stroke in items[i][@"strokes"]) {
                CGPoint p = CGPointZero;
                for (NSUInteger k = 0; k < stroke.count; k++) {
                    NSArray *a = stroke[k];
                    p = CGPointMake([a[0] doubleValue], [a[1] doubleValue]);
                    double at = t0 + [a[2] doubleValue];
                    WaitUntil(at);
                    late = MAX(late, Now() - at);
                    Send(p, k == 0 ? kDown : kMove, size);
                }
                WaitUntil(t0 + [[stroke lastObject][2] doubleValue] + 0.008);
                Send(p, kUp, size);
            }
            printf("%lu\t%s\t遅れ最大 %.1f ms\t落とした点 %d\n", i, [items[i][@"id"] description].UTF8String, late * 1000, gDropped);
            fflush(stdout);
            if (dir) [fm createFileAtPath:[dir stringByAppendingPathComponent:[NSString stringWithFormat:@"sent_%lu", i]] contents:nil attributes:nil];
            else usleep(400000);
        }
        dispatch_sync(gQueue, ^{});
        usleep(200000);
    }
    return 0;
}
