#import <Cocoa/Cocoa.h>
#include <stdint.h>

typedef void (*bf_action_cb)(const char *action, const char *arg);

static bf_action_cb g_callback = NULL;

@interface BlackfoldTrayController : NSObject <NSMenuDelegate>
@property (strong, nonatomic) NSStatusItem *statusItem;
@property (strong, nonatomic) NSMenu *menu;
@property (copy, nonatomic) NSString *stateJson;
@property (assign, nonatomic) BOOL isMenuOpen;
@property (assign, nonatomic) BOOL pendingRebuild;
@end

@implementation BlackfoldTrayController

- (instancetype)init {
    self = [super init];
    if (self) {
        self.statusItem = [[NSStatusBar systemStatusBar] statusItemWithLength:NSVariableStatusItemLength];
        NSStatusBarButton *btn = self.statusItem.button;
        if (@available(macOS 11.0, *)) {
            NSImage *img = [NSImage imageWithSystemSymbolName:@"cube.transparent"
                                     accessibilityDescription:@"Blackfold Service"];
            [img setTemplate:YES];
            btn.image = img;
            btn.imagePosition = NSImageLeft;
        } else {
            btn.title = @"BF";
        }
        self.menu = [[NSMenu alloc] initWithTitle:@"Blackfold Service"];
        self.menu.delegate = self;
        self.statusItem.menu = self.menu;
        self.stateJson = @"{}";
        [self rebuildMenu];
    }
    return self;
}

- (void)updateStateJson:(NSString *)json {
    self.stateJson = json ?: @"{}";
    NSData *data = [self.stateJson dataUsingEncoding:NSUTF8StringEncoding];
    NSDictionary *dict = [NSJSONSerialization JSONObjectWithData:data options:0 error:nil];
    NSArray *loaded = [dict isKindOfClass:[NSDictionary class]] ? dict[@"loaded"] : nil;
    NSUInteger count = [loaded isKindOfClass:[NSArray class]] ? loaded.count : 0;
    if (count > 0) {
        self.statusItem.button.title = [NSString stringWithFormat:@" %lu", (unsigned long)count];
    } else {
        self.statusItem.button.title = @"";
    }
    // Never tear down and rebuild an open menu under the user's cursor!
    if (self.isMenuOpen) {
        self.pendingRebuild = YES;
    } else {
        [self rebuildMenu];
    }
}

- (void)menuWillOpen:(NSMenu *)menu {
    (void)menu;
    self.isMenuOpen = YES;
    [self rebuildMenu];
    if (g_callback) {
        g_callback("refresh", "");
    }
}

- (void)menuDidClose:(NSMenu *)menu {
    (void)menu;
    self.isMenuOpen = NO;
    if (self.pendingRebuild) {
        self.pendingRebuild = NO;
        [self rebuildMenu];
    }
}

- (NSMenuItem *)makeActionItem:(NSString *)title action:(NSString *)act arg:(NSString *)arg {
    NSMenuItem *item = [[NSMenuItem alloc] initWithTitle:title
                                                  action:@selector(onMenuItem:)
                                           keyEquivalent:@""];
    item.target = self;
    item.representedObject = @{ @"action": act ?: @"", @"arg": arg ?: @"" };
    return item;
}

- (void)onMenuItem:(NSMenuItem *)sender {
    NSDictionary *rep = sender.representedObject;
    if (![rep isKindOfClass:[NSDictionary class]] || !g_callback) {
        return;
    }
    NSString *act = rep[@"action"] ?: @"";
    NSString *arg = rep[@"arg"] ?: @"";
    g_callback([act UTF8String], [arg UTF8String]);
}

- (void)rebuildMenu {
    [self.menu removeAllItems];
    NSData *data = [self.stateJson dataUsingEncoding:NSUTF8StringEncoding];
    NSDictionary *dict = [NSJSONSerialization JSONObjectWithData:data options:0 error:nil];
    if (![dict isKindOfClass:[NSDictionary class]]) {
        dict = @{};
    }

    BOOL online = [dict[@"online"] boolValue];
    NSString *header = dict[@"header"] ?: (online ? @"Blackfold Service" : @"Blackfold Service (Starting…)");
    NSMenuItem *hdrItem = [[NSMenuItem alloc] initWithTitle:header action:nil keyEquivalent:@""];
    hdrItem.enabled = NO;
    [self.menu addItem:hdrItem];

    NSString *hw = dict[@"hardware"];
    if ([hw isKindOfClass:[NSString class]] && hw.length > 0) {
        NSMenuItem *hwItem = [[NSMenuItem alloc] initWithTitle:hw action:nil keyEquivalent:@""];
        hwItem.enabled = NO;
        [self.menu addItem:hwItem];
    }
    [self.menu addItem:[NSMenuItem separatorItem]];

    // Quick Launch: Chat, Coding Sessions, Terminal, and TUI Monitors
    NSArray *loaded = dict[@"loaded"];
    NSArray *installed = dict[@"installed"];
    NSString *defaultChat = [dict[@"default_chat_model"] isKindOfClass:[NSString class]]
                                ? dict[@"default_chat_model"]
                                : @"";

    if (defaultChat.length > 0) {
        [self.menu addItem:[self makeActionItem:[NSString stringWithFormat:@"Open Chat (%@)…", defaultChat]
                                         action:@"chat"
                                            arg:defaultChat]];
    } else {
        [self.menu addItem:[self makeActionItem:@"Open Chat in Terminal…"
                                         action:@"chat"
                                            arg:@""]];
    }

    // Coding Sessions submenu bound to the active local blackfoldd model
    NSArray *tools = dict[@"tools"];
    NSUInteger toolCount = [tools isKindOfClass:[NSArray class]] ? tools.count : 0;
    NSString *toolsTitle = defaultChat.length > 0
        ? [NSString stringWithFormat:@"Coding Sessions → %@ (%lu)", defaultChat, (unsigned long)toolCount]
        : [NSString stringWithFormat:@"Coding Sessions (%lu)", (unsigned long)toolCount];
    NSMenuItem *toolsItem = [[NSMenuItem alloc] initWithTitle:toolsTitle
                                                       action:nil
                                                keyEquivalent:@""];
    NSMenu *toolsSub = [[NSMenu alloc] init];
    if ([tools isKindOfClass:[NSArray class]] && tools.count > 0) {
        for (NSDictionary *t in tools) {
            NSString *tid = t[@"id"] ?: @"";
            NSString *tlabel = t[@"label"] ?: tid;
            if (tid.length > 0) {
                NSString *argVal = defaultChat.length > 0
                    ? [NSString stringWithFormat:@"%@|%@", tid, defaultChat]
                    : tid;
                [toolsSub addItem:[self makeActionItem:tlabel action:@"tool" arg:argVal]];
            }
        }
        [toolsSub addItem:[NSMenuItem separatorItem]];
    } else {
        NSMenuItem *none = [[NSMenuItem alloc] initWithTitle:@"No local-compatible coding CLIs found"
                                                      action:nil
                                               keyEquivalent:@""];
        none.enabled = NO;
        [toolsSub addItem:none];
        [toolsSub addItem:[NSMenuItem separatorItem]];
    }
    [toolsSub addItem:[self makeActionItem:@"New Terminal (Blackfold Env)…"
                                    action:@"open_terminal"
                                       arg:@""]];
    toolsItem.submenu = toolsSub;
    [self.menu addItem:toolsItem];

    [self.menu addItem:[self makeActionItem:@"Monitor Local Service (blackfoldd)…"
                                     action:@"open_monitor"
                                        arg:@""]];
    if (defaultChat.length > 0) {
        [self.menu addItem:[self makeActionItem:[NSString stringWithFormat:@"Monitor Model Usage (%@)…", defaultChat]
                                         action:@"open_monitor"
                                            arg:defaultChat]];
    }
    if ([dict[@"has_tokenmaxxing"] boolValue]) {
        [self.menu addItem:[self makeActionItem:@"Open Remote Fleet Monitor (tokenmaxxing)…"
                                         action:@"open_tokenmaxxing"
                                            arg:@""]];
    }
    [self.menu addItem:[self makeActionItem:@"Open Terminal (Blackfold Env)…"
                                     action:@"open_terminal"
                                        arg:@""]];

    [self.menu addItem:[NSMenuItem separatorItem]];

    // Running models section
    NSMenuItem *runHdr = [[NSMenuItem alloc] initWithTitle:@"Running Models" action:nil keyEquivalent:@""];
    runHdr.enabled = NO;
    [self.menu addItem:runHdr];

    if ([loaded isKindOfClass:[NSArray class]] && loaded.count > 0) {
        for (NSDictionary *m in loaded) {
            NSString *name = m[@"name"] ?: @"model";
            NSString *label = m[@"label"] ?: name;
            NSMenuItem *item = [[NSMenuItem alloc] initWithTitle:label action:nil keyEquivalent:@""];
            NSMenu *sub = [[NSMenu alloc] init];
            [sub addItem:[self makeActionItem:@"Open Chat in Terminal…" action:@"chat" arg:name]];
            [sub addItem:[self makeActionItem:@"Monitor Model Usage…" action:@"open_monitor" arg:name]];
            if ([tools isKindOfClass:[NSArray class]] && tools.count > 0) {
                NSMenuItem *codeItem = [[NSMenuItem alloc] initWithTitle:@"Start Coding Session" action:nil keyEquivalent:@""];
                NSMenu *codeSub = [[NSMenu alloc] init];
                for (NSDictionary *t in tools) {
                    NSString *tid = t[@"id"] ?: @"";
                    NSString *tlabel = t[@"label"] ?: tid;
                    if (tid.length > 0) {
                        NSString *argVal = [NSString stringWithFormat:@"%@|%@", tid, name];
                        [codeSub addItem:[self makeActionItem:tlabel action:@"tool" arg:argVal]];
                    }
                }
                codeItem.submenu = codeSub;
                [sub addItem:codeItem];
            }
            NSString *endpoint = m[@"endpoint"] ?: @"";
            if (endpoint.length > 0) {
                [sub addItem:[self makeActionItem:[NSString stringWithFormat:@"Copy Endpoint (%@)", endpoint]
                                           action:@"copy"
                                              arg:endpoint]];
            }
            [sub addItem:[NSMenuItem separatorItem]];
            [sub addItem:[self makeActionItem:@"Unload Model" action:@"stop" arg:name]];
            item.submenu = sub;
            [self.menu addItem:item];
        }
        [self.menu addItem:[self makeActionItem:@"Stop All Running Models" action:@"stop_all" arg:@""]];
    } else {
        NSMenuItem *none = [[NSMenuItem alloc] initWithTitle:@"  None loaded (0 B)" action:nil keyEquivalent:@""];
        none.enabled = NO;
        [self.menu addItem:none];
    }

    [self.menu addItem:[NSMenuItem separatorItem]];

    // Installed models submenu (each model can be chatted, coded with, monitored, or loaded)
    NSMenuItem *instMenuItem = [[NSMenuItem alloc] initWithTitle:[NSString stringWithFormat:@"Installed Models (%lu)",
                                                                  (unsigned long)([installed isKindOfClass:[NSArray class]] ? installed.count : 0)]
                                                          action:nil
                                                   keyEquivalent:@""];
    NSMenu *instSub = [[NSMenu alloc] init];
    if ([installed isKindOfClass:[NSArray class]] && installed.count > 0) {
        for (NSDictionary *m in installed) {
            NSString *name = m[@"name"] ?: @"model";
            NSString *label = m[@"label"] ?: name;
            NSMenuItem *mItem = [[NSMenuItem alloc] initWithTitle:label action:nil keyEquivalent:@""];
            NSMenu *mSub = [[NSMenu alloc] init];
            [mSub addItem:[self makeActionItem:@"Open Chat in Terminal…" action:@"chat" arg:name]];
            [mSub addItem:[self makeActionItem:@"Monitor Model Usage…" action:@"open_monitor" arg:name]];
            if ([tools isKindOfClass:[NSArray class]] && tools.count > 0) {
                NSMenuItem *codeItem = [[NSMenuItem alloc] initWithTitle:@"Start Coding Session" action:nil keyEquivalent:@""];
                NSMenu *codeSub = [[NSMenu alloc] init];
                for (NSDictionary *t in tools) {
                    NSString *tid = t[@"id"] ?: @"";
                    NSString *tlabel = t[@"label"] ?: tid;
                    if (tid.length > 0) {
                        NSString *argVal = [NSString stringWithFormat:@"%@|%@", tid, name];
                        [codeSub addItem:[self makeActionItem:tlabel action:@"tool" arg:argVal]];
                    }
                }
                codeItem.submenu = codeSub;
                [mSub addItem:codeItem];
            }
            [mSub addItem:[NSMenuItem separatorItem]];
            [mSub addItem:[self makeActionItem:@"Load Model into Memory" action:@"load" arg:name]];
            mItem.submenu = mSub;
            [instSub addItem:mItem];
        }
    } else {
        NSMenuItem *empty = [[NSMenuItem alloc] initWithTitle:@"No models found" action:nil keyEquivalent:@""];
        empty.enabled = NO;
        [instSub addItem:empty];
    }
    instMenuItem.submenu = instSub;
    [self.menu addItem:instMenuItem];

    // Optional P2P Seeding (PirateFace / OpenFace BEP-52)
    BOOL seeding = [dict[@"seeding_enabled"] boolValue];
    NSString *p2pSummary = dict[@"p2p_summary"] ?: @"P2P Seeding (PirateFace / OpenFace): OFF";
    NSMenuItem *p2pToggle = [self makeActionItem:p2pSummary
                                          action:@"toggle_seeding"
                                             arg:(seeding ? @"off" : @"on")];
    p2pToggle.state = seeding ? NSControlStateValueOn : NSControlStateValueOff;
    [self.menu addItem:p2pToggle];

    [self.menu addItem:[NSMenuItem separatorItem]];
    [self.menu addItem:[self makeActionItem:@"Open Models Folder…" action:@"open_models" arg:@""]];
    [self.menu addItem:[self makeActionItem:@"Open Service Logs…" action:@"open_logs" arg:@""]];
    [self.menu addItem:[NSMenuItem separatorItem]];
    [self.menu addItem:[self makeActionItem:@"Quit Blackfold Service" action:@"quit" arg:@""]];
}

@end

static BlackfoldTrayController *g_controller = NULL;

void bf_tray_run(bf_action_cb cb) {
    @autoreleasepool {
        g_callback = cb;
        NSApplication *app = [NSApplication sharedApplication];
        [app setActivationPolicy:NSApplicationActivationPolicyAccessory];
        g_controller = [[BlackfoldTrayController alloc] init];
        [app run];
    }
}

void bf_tray_update_json(const char *json_utf8) {
    if (!json_utf8) return;
    @autoreleasepool {
        NSString *copy = [NSString stringWithUTF8String:json_utf8];
        if (!copy) return;
        dispatch_async(dispatch_get_main_queue(), ^{
            if (g_controller) {
                [g_controller updateStateJson:copy];
            }
        });
    }
}

void bf_tray_copy_clipboard(const char *text_utf8) {
    if (!text_utf8) return;
    @autoreleasepool {
        NSString *copy = [NSString stringWithUTF8String:text_utf8];
        if (!copy) return;
        dispatch_async(dispatch_get_main_queue(), ^{
            NSPasteboard *pb = [NSPasteboard generalPasteboard];
            [pb clearContents];
            [pb setString:copy forType:NSPasteboardTypeString];
        });
    }
}

void bf_tray_quit(void) {
    dispatch_async(dispatch_get_main_queue(), ^{
        [NSApp terminate:nil];
    });
}
