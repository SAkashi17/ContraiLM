"""一筆の試し（計画書 第 2 版の実験 0）の画面を作る。

Codex が作った試しの画面（pilot/index.html）を元にして、「記録を、この画面を配っている Mac に送る」部分だけを足す。
なぞりを記録する処理（begin・moved・finish・decide）と、出題する 14 文（練習 2 文＋本番 12 文）は、元のまま 1 文字も変えない。

  python build_onestroke_pilot.py <元の index.html>            # pilot/onestroke_pilot.html を作る（あれば止まる）
  python build_onestroke_pilot.py <元の index.html> --check    # 今ある pilot/onestroke_pilot.html が、元＋下の変更と同じかを確かめる
  python build_onestroke_pilot.py <元の index.html> --set set2  # 2 組目：文を pilot/stimuli_set2.json の 14 文に替えて、pilot/onestroke_pilot_set2.html を作る
  python build_onestroke_pilot.py <元の index.html> --collect   # 収集用：文をサーバーから受け取る画面 pilot/onestroke_collect.html を作る（2026-12-14）
  python build_onestroke_pilot.py <元の index.html> --collect --multi   # 続けてなぞる収集：指を離しても文が終わらない画面 pilot/onestroke_collect_multi.html（2026-12-15）

置き場所は static/ の外（pilot/）。server.py が --pilot のときだけ /pilot から配る（/static からは開けない）。

変えるのは次の所だけ（どれも、元の文字列がちょうど 1 回だけ現れることを確かめてから置き換える）:
  1. 外への通信の制限（CSP）に、同じサーバーへの送信（connect-src 'self'）を足す。ほかのサーバーへは、今までどおり送れない。
  2. 説明の文（「このページは記録を送信しません」など）を、実際の動きに合わせる。なぞり方に、速さとずれの扱いの 1 行を足す。
  3. 始める前の欄：参加者 ID を必ず入れてもらう。なぞる指を選んでもらう（記録に note として残す。これまでの収集と同じ 3 択）。
  4. 画面の下に、送った結果の表示（syncNote）と「Mac にもう一度送る」ボタンを足す。表示が変わってもページの高さが変わらないように、
     表示の欄（syncNote・saveNote・preflight）の高さを固定する（高さが変わると、なぞっている最中にキーボードが動くため）。
  5. スクリプトの最後に、送る処理（sync）を足す。確定・やり直しのボタンを押したとき、指を離した直後、画面が裏に回るとき、
     送れなかったあと（2 秒おき）に、その時点までの全部の記録を送る。「全部届きました」と出すのは、最後の文まで確定して、その中身が届いたときだけ。
  6. 下に引いて読み込み直す動きを止める（overscroll-behavior: none。これまでの収集画面と同じ）。
  7. なぞっている最中にキーボードの位置が動いたら（スクロールなど）、その線を中断（resize）として扱う（元の resize の扱いと同じ）。
  8. 開いたときに Mac に届くかを確かめ、届かなければ、始めるボタンの上に注意を出したままにする。
元のファイルが変わっていたら（sha256 が違えば）止まる。
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "pilot" / "onestroke_pilot.html"
SRC_SHA256 = "ea0fe6c90dba7b92db85fb6b6676bf79d5c0d9ba98b62c440cbb6f8b8434f7cf"   # 元の pilot/index.html（2026-12-13 の版）

ADD_JS = r"""
/* ==== ここから追加（build_onestroke_pilot.py）：記録を、この画面を配っている Mac に送る ====
   上の記録の処理（begin・moved・finish・decide）は元のまま。その時点までの全部の記録（下の「保存」で書き出すものと同じ JSON）を、
   同じサーバーの /api/pilot に送る。送るのは、確定・やり直しのボタンを押したとき、指を離した直後、画面が裏に回るとき、
   送れなかったあと（2 秒おきに確かめる）。送れなくても、なぞりは続けられる（次に送るときに、それまでの分も一緒に届く）。 */
const KEY = new URLSearchParams(location.search).get("key") || "";
let syncSeq = 0, syncBusy = false, syncAgain = false, sentMark = "", sentN = 0;
function mark() {                       // 記録の今の状態の目印（なぞりの数、最後のなぞりの状態、全部終えたか）
  const last = session.attempts[session.attempts.length-1];
  return session.attempts.length + ":" + (last ? last.status : "") + ":" + session.completed;
}
function syncNote(message,warning=false) {
  el("syncNote").textContent = message;
  el("syncNote").classList.toggle("warn",warning);
  el("resend").classList.toggle("off",!warning || !KEY);
}
function sentState() {                  // 今の記録が全部届いているときの表示
  if (session.completed) {
    dirty = false;
    syncNote("全部の記録（なぞり " + sentN + " 回分）が Mac に届きました。ページを閉じて大丈夫です。");
  } else {
    syncNote("Mac に保存しました（なぞり " + sentN + " 回分まで）。");
  }
}
async function sync() {
  if (!session || !session.attempts.length) return;
  if (!KEY) {
    syncNote("URL に合言葉（key）がないので、Mac には送っていません。下の「保存」でこの端末に残してください。",true);
    return;
  }
  if (syncBusy) { syncAgain = true; return; }
  syncBusy = true;
  try {
    do {
      syncAgain = false;
      if (mark() === sentMark) { sentState(); continue; }      // 今の中身はもう届いている（送らない）
      const body = JSON.stringify(session), sending = mark(), n = session.attempts.length;
      if (!el("syncNote").classList.contains("warn")) syncNote("Mac に送っています…（なぞり " + n + " 回分）");
      const ctl = new AbortController();
      const timer = setTimeout(() => ctl.abort(),15000);
      try {
        // 画面が裏に回るときは、ページが閉じても送り終えられるように keepalive を付ける（大きすぎる中身には付けられない）
        const keepalive = document.visibilityState === "hidden" && body.length < 60000;
        const res = await fetch("/api/pilot?seq=" + (++syncSeq),{method:"POST",cache:"no-store",signal:ctl.signal,keepalive,
          headers:{"content-type":"application/json","x-key":KEY},body});
        if (res.status === 403) throw new Error("合言葉が違います。サーバーを起動し直していませんか");
        if (res.status === 404) throw new Error("サーバーが一筆の試し用（--pilot）で動いていません");
        if (!res.ok) throw new Error("HTTP " + res.status);
        const info = await res.json();
        if (!info.stored) throw new Error("Mac の側で保存されませんでした");
        sentMark = sending;
        sentN = info.n_attempts;
        if (sending === mark()) sentState();
        else syncNote("Mac に保存しました（なぞり " + sentN + " 回分まで）。");
      } catch (err) {
        syncNote("まだ Mac に送れていません（" + (err?.name === "AbortError" ? "時間切れ" : (err?.message || err)) +
          "）。数秒おきに送り直します。直らなければ、下の「保存」でこの端末に残してください。",true);
      } finally {
        clearTimeout(timer);
      }
    } while (syncAgain);
  } finally {
    syncBusy = false;
  }
}
function syncIfNeeded() {               // まだ届いていない記録があれば送る（なぞっている最中は送らない）
  if (session && session.attempts.length && KEY && !active && mark() !== sentMark) sync();
}
for (const id of ["confirm","cut","again","resend"]) el(id).addEventListener("click",() => { sync(); });
setInterval(syncIfNeeded,2000);
window.addEventListener("online",syncIfNeeded);
// 指を離した直後（元の処理が線を記録に入れたあと）にも送る
for (const type of ["pointerup","pointercancel"]) window.addEventListener(type,() => setTimeout(syncIfNeeded,0));
// 画面が裏に回るとき・閉じるときにも送る（元の処理が、なぞりの途中なら hidden の中断として記録に入れたあと）
document.addEventListener("visibilitychange",() => { syncIfNeeded(); });
window.addEventListener("pagehide",() => { syncIfNeeded(); });

/* なぞっている最中に、キーボードの位置が動いたら（ページのスクロールなど）、その線は中断として扱う
   （元の処理は、なぞり始めのキーボードの位置で座標を計算し続けるので、動くと線がずれて記録される。元の resize の扱いと同じ）。 */
window.addEventListener("scroll",ev => {
  if (!active) return;
  const rect = canvas.getBoundingClientRect();
  if (["left","top","width","height"].some(k => Math.abs(rect[k]-active.rect[k])>0.1)) finish("resize",ev);
},true);

/* 始める前：参加者 ID と、なぞる指を必ず入れてもらう。指・端末の種類・画面の向きは、記録に note として残す（元の項目は変えない）。 */
el("intro").addEventListener("click",ev => {
  if (ev.target !== el("start") || session) return;
  const pid = el("pid").value.normalize("NFKC").replace(/\s+/g,"").toUpperCase();   // 全角で入っても通す
  el("pid").value = pid;
  let message = "";
  if (!/^P[0-9]{2,3}$/.test(pid)) message = "参加者 ID を入れてください（P と数字 2〜3 桁。例 P01）。";
  else if (!document.querySelector('input[name="finger"]:checked')) message = "なぞる指を選んでください。";
  el("startError").textContent = message;
  if (message) {
    ev.stopPropagation();
    ev.preventDefault();
  }
},true);
el("start").addEventListener("click",() => {
  if (!session || session.note) return;
  session.note = {finger:document.querySelector('input[name="finger"]:checked')?.value || "",
    device:{ua:navigator.userAgent,dpr:window.devicePixelRatio,screen:[screen.width,screen.height],touch:navigator.maxTouchPoints || 0},
    orientation:(screen.orientation && screen.orientation.type) || (innerWidth > innerHeight ? "landscape" : "portrait"),
    viewport:[innerWidth,innerHeight],page:"onestroke_pilot+sync-v3"};
});

/* 開いたときに、Mac に届くかを確かめておく（届かないまま始めてしまわないように）。結果は、入力の検査とは別の欄に出したままにする。 */
(async () => {
  const warn = msg => { el("preflight").textContent = msg; };
  if (!KEY) {
    warn("この URL には合言葉（key）がないので、記録を Mac に送れません。QR コードから開き直してください。");
    return;
  }
  warn("Mac に届くかを確かめています…");
  const ctl = new AbortController();
  const timer = setTimeout(() => ctl.abort(),8000);
  try {
    const res = await fetch("/api/pilot",{cache:"no-store",headers:{"x-key":KEY},signal:ctl.signal});
    if (res.status === 403) throw new Error("合言葉が違います。QR コードを読み直してください");
    if (!res.ok) throw new Error(res.status === 404 ? "サーバーが一筆の試し用（--pilot）で動いていません" : "HTTP " + res.status);
    warn("");
  } catch (err) {
    warn("Mac に届くかを確かめられませんでした（" + (err?.name === "AbortError" ? "時間切れ" : (err?.message || err)) +
      "）。このまま始めると、記録が Mac に残りません。");
  } finally {
    clearTimeout(timer);
  }
})();
"""

# (元の文字列, 置き換える文字列)。元の文字列は、ちょうど 1 回だけ現れること
EDITS: list[tuple[str, str]] = [
    ("<title>一筆で一文 ｜ 日本語なぞり入力</title>\n",
     "<title>一筆で一文 ｜ 日本語なぞり入力</title>\n"
     "<!-- Codex の試しの画面（pilot/index.html、sha256 ea0fe6c9…）に、記録を Mac へ送る部分を足したもの。"
     "作り方は webapp/build_onestroke_pilot.py。このファイルは直接書き換えない -->\n"),
    ("content=\"default-src 'none'; script-src 'unsafe-inline';",
     "content=\"default-src 'none'; connect-src 'self'; script-src 'unsafe-inline';"),
    ("#saveNote {margin-top:6px}\n",
     "#saveNote {margin-top:6px}\n"
     "html,body {overscroll-behavior:none}\n"
     "#saveNote {min-height:4.8em}\n#preflight {color:var(--rust);font-size:14px;min-height:1.6em}\n"
     "#syncNote {margin-bottom:8px;min-height:8em}\n#resend {margin-bottom:8px}\n#resend.off {visibility:hidden}\n"
     "fieldset {border:1px solid var(--rule);border-radius:12px;margin:12px 0;padding:8px 14px 10px;background:white}\n"
     "legend {font-size:14px;color:var(--muted);padding:0 6px}\nfieldset label {display:block;padding:7px 0}\nfieldset input {margin-right:8px}\n"),
    ("<li>指を離して線を確認し、確定します。途中で離れたら、その文の最初からやり直せます。</li>\n",
     "<li>指を離して線を確認し、確定します。途中で離れたら、その文の最初からやり直せます。</li>\n"
     "<li>ふだん文章を打つつもりで、できるだけ速くなぞってください。キーから多少ずれても、最後までなぞれていれば確定してください（きれいになぞり直す必要はありません）。</li>\n"),
    ("<label for=\"pid\">参加者ID <span class=\"sub\">（任意）</span></label>",
     "<label for=\"pid\">参加者ID <span class=\"sub\">（例 P01）</span></label>"),
    ("<p id=\"startError\" role=\"alert\"></p>\n",
     "<fieldset><legend>なぞる指（最後まで同じ指で）</legend>\n"
     "<label><input type=\"radio\" name=\"finger\" value=\"one_thumb\"> 片手の親指</label>\n"
     "<label><input type=\"radio\" name=\"finger\" value=\"index\"> 人差し指</label>\n"
     "<label><input type=\"radio\" name=\"finger\" value=\"other\"> その他</label>\n</fieldset>\n"
     "<p id=\"startError\" role=\"alert\"></p>\n<p id=\"preflight\" role=\"status\"></p>\n"),
    ("<p class=\"sub\">名前は入力しないでください。記録するのはID、軌跡と時間、入力方法、キー寸法、やり直しを含む操作履歴です。</p>",
     "<p class=\"sub\">名前は入力しないでください。記録するのはID、なぞる指、軌跡と時間、入力方法、キー寸法、やり直しを含む操作履歴、端末の種類（ブラウザの情報）です。</p>"),
    ("<p class=\"sub\">このページは記録を送信しません。途中でも保存・終了できます。保存せずにページを閉じると記録が消えます。</p>",
     "<p class=\"sub\">記録は、なぞるたびに、このページを配っている Mac に送ります（同じ Wi-Fi の中だけで、外には送りません）。"
     "途中でも終了できます。送れていないときは、画面の下に赤い表示が出ます。ページを読み込み直すと最初からになるので、終わるまで読み込み直さないでください。</p>"),
    ("<p>練習を含むすべての試行を、下のボタンからこの端末に保存できます。</p>",
     "<p>記録を Mac に送っています。<b>下に「全部の記録が Mac に届きました」と出るまで、このページを閉じないでください。</b>"
     "念のため、下のボタンからこの端末にも保存できます。</p>"),
    ("<p class=\"sub\">数値は練習を除く12文の集計です。ページを閉じる前に、保存先にファイルがあるかご確認ください。</p>",
     "<p class=\"sub\">数値は練習を除く12文の集計です。</p>"),
    ("<footer id=\"foot\" hidden>\n",
     "<footer id=\"foot\" hidden>\n<p id=\"syncNote\" class=\"sub\" role=\"status\"></p>\n"
     "<button class=\"export off\" id=\"resend\">Mac にもう一度送る</button>\n"),
    ("    setTimeout(() => URL.revokeObjectURL(url),60000);\n  }\n};\n</script>",
     "    setTimeout(() => URL.revokeObjectURL(url),60000);\n  }\n};\n" + ADD_JS + "</script>"),
]


STIM_OPEN = '<script type="application/json" id="stimuli">\n'
BANDS = ("short", "medium", "long")


def load_stimuli(path: Path) -> list:
    """別の組の文（pilot/stimuli_<組>.json）を読み、画面が前提にしている形かを確かめる：練習 2 文のあとに本番 12 文（短・中・長が 4 文ずつ）。"""
    import json
    sys.path.insert(0, str(HERE.parent / "common"))
    from kana_romaji import kana_to_romaji
    stim = json.loads(path.read_text(encoding="utf-8"))["stimuli"]
    if len(stim) != 14 or [s[1] for s in stim[:2]] != ["practice", "practice"]:
        raise SystemExit(f"{path.name}: 練習 2 文＋本番 12 文の 14 文にする（画面の表示が 2 文・12 文で決め打ちのため）")
    if sorted(s[1] for s in stim[2:]) != sorted(BANDS * 4):
        raise SystemExit(f"{path.name}: 本番は、短・中・長が 4 文ずつ")
    if len({s[0] for s in stim}) != 14:
        raise SystemExit(f"{path.name}: 文の id が重なっている")
    for sid, band, surf, read in stim:
        kana_to_romaji(read, "hepburn")                    # 打てない読み（ひらがな以外など）なら ValueError
        if not surf or not read:
            raise SystemExit(f"{path.name}: {sid} の表記か読みが空")
    return stim


# ---------------------------------------------------------------- 収集用の画面（--collect。2026-12-14 追加）
# 試しの画面と同じ記録の処理（begin・moved・finish・decide）と送る処理（ADD_JS）を使い、次の所だけを変える：
#   ・本番の文を、サーバー（/api/os_sentences）から受け取る。参加者ごとに、まだなぞっていない文を、1 回 20 文ずつ（server.py --os_batch）。
#     練習の 2 文は画面に固定（2 組目と同じ：短い文と長い文）。
#   ・同意の欄（必須）。協力者に使えるように、記録するもの・使い道・やめ方を書く。
#   ・表示の「2 文」「12 文」の決め打ちを、受け取った文の数にする。終わりの画面の文。
#   ・記録の note に、page:"onestroke_collect" と、受け取った文の組（set）を入れる。
COLLECT_PRACTICE = [["P03", "practice", "手紙を書いた", "てがみをかいた"],
                    ["P04", "practice", "来週の会議の資料を早めに作る", "らいしゅうのかいぎのしりょうをはやめにつくる"]]

COLLECT_EDITS: list[tuple[str, str]] = [
    ("<title>一筆で一文 ｜ 日本語なぞり入力</title>", "<title>一筆で一文：データ収集 ｜ 日本語なぞり入力</title>"),
    ("<span class=\"tag\">動作確認用</span>", "<span class=\"tag\">データ収集</span>"),
    ("<p>スマホのキーボードで、指を離さずに一文をなぞります。練習は2文、そのあとに長さの違う12文が続きます。</p>",
     "<p>スマホのキーボードで、指を離さずに一文をなぞります。練習の 2 文のあと、1 回に 20 文ずつなぞります（5 分ほど）。"
     "途中でやめても、次に開いたときは、まだなぞっていない文から始まります。</p>"),
    ("<progress id=\"progress\" aria-label=\"確定済みの文数\" max=\"14\" value=\"0\"></progress>",
     "<progress id=\"progress\" aria-label=\"確定済みの文数\" max=\"22\" value=\"0\"></progress>"),
    ("(index-1)+\" / 12 文\";", "(index-1)+\" / \"+(stimuli.length-2)+\" 文\";"),
    ("<h1>12文を入力しました</h1>", "<h1>この回の文を入力しました</h1>"),
    ("<p class=\"sub\">数値は練習を除く12文の集計です。</p>",
     "<p class=\"sub\">数値は、練習を除く、この回の文の集計です。続けるときは、下に「全部の記録が Mac に届きました」と出たのを確かめてから、"
     "ページを読み込み直してください（次の 20 文が出ます）。</p>"),
    ("<p id=\"startError\" role=\"alert\"></p>\n<p id=\"preflight\" role=\"status\"></p>\n",
     "<div class=\"panel\" id=\"consentBox\"><h2>参加の説明</h2><ol>"
     "<li>人工知能演習の自由課題で、スマホのキーボードをなぞって日本語の文を入力する仕組みを研究しています。</li>"
     "<li>記録するのは、参加者 ID、なぞる指、指の軌跡と時刻、端末の種類（ブラウザの情報）です。名前やメールアドレスは記録しません。</li>"
     "<li>記録は、研究（授業の発表と、学会発表の可能性があります）のためのモデルの学習と評価にだけ使い、個人が分からない形で扱います。</li>"
     "<li>いつでも途中でやめられます。参加者 ID を伝えてもらえれば、あとから記録を削除します。</li></ol>"
     "<label><input type=\"checkbox\" id=\"consent\"> 上の説明を読み、参加に同意します</label></div>\n"
     "<p id=\"startError\" role=\"alert\"></p>\n<p id=\"preflight\" role=\"status\"></p>\n"),
    ('page:"onestroke_pilot+sync-v3"', 'page:"onestroke_collect+sync-v3",set:(window.osSet || ""),consent:true'),
]

ADD_JS_COLLECT = r"""
/* ==== ここから追加（build_onestroke_pilot.py --collect）：本番の文をサーバーから受け取る ====
   「練習を始める」を押したとき、ID・指・同意がそろっていれば、まだ文を受け取っていない間は、押したことを止めて、
   /api/os_sentences から文を受け取り、stimuli（練習 2 文の配列）の後ろに足してから、もう一度押す。
   この処理は、document の捕捉（capture）で動くので、上の #intro の検査より先に動く。入力がそろわないときは何もしない（上の検査が文を出す）。 */
let osLoaded = "", osLoading = false;
document.addEventListener("click",async ev => {
  if (ev.target !== el("start") || session) return;
  const pid = el("pid").value.normalize("NFKC").replace(/\s+/g,"").toUpperCase();
  if (!/^P[0-9]{2,3}$/.test(pid) || !document.querySelector('input[name="finger"]:checked')) return;
  if (!el("consent").checked) {
    ev.stopPropagation(); ev.preventDefault();
    el("startError").textContent = "参加に同意する欄にチェックしてください。";
    return;
  }
  if (osLoaded === pid) return;                            // 受け取り済み：そのまま始める
  ev.stopPropagation(); ev.preventDefault();
  if (osLoading) return;
  osLoading = true;
  el("startError").textContent = "文を受け取っています…";
  try {
    const res = await fetch("/api/os_sentences?pid=" + encodeURIComponent(pid),{cache:"no-store",headers:{"x-key":KEY}});
    if (res.status === 403) throw new Error("合言葉が違います。QR コードを読み直してください");
    if (res.status === 404) throw new Error("サーバーが一筆の収集用（--collect_os）で動いていません");
    if (!res.ok) throw new Error("HTTP " + res.status);
    const data = await res.json();
    if (!data.trials.length) {
      el("startError").textContent = pid + " は、用意した文をすべてなぞり終えています。実験担当に伝えてください。";
      return;
    }
    stimuli.length = 2;                                    // 練習の 2 文だけを残して、受け取った文を足す
    for (const t of data.trials) stimuli.push(t);
    window.osSet = data.set || "";
    el("progress").max = stimuli.length;
    osLoaded = pid;
    el("startError").textContent = "";
    el("pid").value = pid;
    el("start").click();                                   // 受け取ったので、もう一度押す（今度は上の処理を素通りする）
  } catch (err) {
    el("startError").textContent = "文を受け取れませんでした（" + (err?.message || err) + "）。";
  } finally {
    osLoading = false;
  }
},true);
"""


# ---------------------------------------------------------------- 続けてなぞる収集の画面（--collect --multi。2026-12-15 追加）
# 本人（P01）の「一文丸々だと、途中でミスると最初からやり直すのが面倒」を受けて：指を離しても、その文は終わらない。
#   ・指を離すと、その線は今の文の「1 本」としてたまる（確定の確認は出さない）。そのまま次の線をなぞれば続きになる。
#     どこから続けるか（次のキーから・離れたキーに置き直す）は指示しない（自然な続け方を記録する）。
#   ・ボタンは「確定して次へ」「最後の 1 本を消す」「最初からやり直す」。消した線・やり直した線も、記録に残す。
#   ・中断された線（2 本目の指・画面の切り替えなど）も 1 本として残す（違っていれば、本人が消す）。短い線（タップ）も 1 本。
#   ・記録の形式は nazori-one-stroke-v2（v1 の項目はそのままで、行ごとに entry（何回目の入力か。やり直すと増える）と
#     piece（その入力の何本目か）と tap を足す。status は piece（まだ決めていない）・accepted・undone（消した）・retry（やり直した）。
#     記録が変わるたびに session.rev を 1 増やし、送るかどうかの目印にする）。
#   ・検査（2026-12-15、llm/results/collect/check_2026-12-15）で見つかった不具合への対応：
#     (1) 記録の控えをこの端末のブラウザに残し（localStorage）、届いたら消す。次に開いたとき、届いていない控えを送る。
#     (2) 前の指が離れきる前に別の指でなぞり始めても、そのまま新しい 1 本として記録する（キーボードの外に触れた指は無視する）。
#     (3) 説明文の高さを 3 行分に固定し、なぞり始めでは、説明文を変えたあとでキーボードの位置を測る（狭い画面で座標が縦にずれるのを防ぐ）。
#     (4) 見た目だけのキー（シフト・4 段目）のタップは線に入れない。削除キーのタップは「最後の 1 本を消す」と同じ。
#     (5) 前の線を離して 0.1 秒以内の、0.1 秒より短いタップ（指の跳ね返り）は、線に入れない。(4)(5) は status undone・reason key_*／bounce で記録には残す。
#     (6) 確定を取り消す「前の文に戻る」（次の文をなぞり始めるまで）。戻した線には reopened を付ける。
#   ・収集用の画面（--collect）を作ってから、下の所を置き換える。記録の処理（begin・finish・decide）と線の描き方は、この形に合わせて書き換える。
MULTI_CSS = ("#task #state {min-height:4.6em}\n#back {margin-top:8px}\n#controls {margin-top:6px}\n#review button:disabled {opacity:.45}\n#task #keys {border-radius:0;box-shadow:none}\n"
             "@media(max-width:600px) {#task #pad {width:100vw;margin-left:calc(50% - 50vw);margin-right:0}}\n")   # スマホでは画面の端から端まで

MULTI_DRAW = r"""  const lines = pieces.map(r => r.points);
  if (active?.row) lines.push(active.row.points);
  if (!lines.some(l => l.length)) return;
  const xy = p => [(p[0]+0.5)*W + (g.ox||0),(p[1]+0.5)*H + (g.oy||0)];
  ctx.lineCap = ctx.lineJoin = "round";
  ctx.lineWidth = Math.max(3, W * 0.12);
  lines.forEach((points,i) => {
    if (!points.length) return;
    const newest = i === lines.length-1;
    ctx.strokeStyle = newest ? "rgba(72,214,180,0.85)" : "rgba(72,214,180,0.38)";   // 前の線は薄く
    ctx.beginPath();
    ctx.moveTo(...xy(points[0]));
    for (const p of points) ctx.lineTo(...xy(p));
    ctx.stroke();
    ctx.fillStyle = newest ? "rgba(72,214,180,1)" : "rgba(72,214,180,0.5)";      // 線の始まり
    ctx.beginPath();
    ctx.arc(...xy(points[0]),W * 0.08,0,2*Math.PI);
    ctx.fill();
  });
  const last = lines[lines.length-1].length ? lines[lines.length-1] : lines.filter(l => l.length).pop();
  ctx.fillStyle = "#ff8a3d";                                                    // いちばん新しい線の終わり
  ctx.beginPath();
  ctx.arc(...xy(last[last.length-1]),W * 0.15,0,2*Math.PI);
  ctx.fill();
}"""

MULTI_CONTROLS = r"""function controls() {
  const has = pieces.length > 0;
  el("review").hidden = !has;
  el("guide").hidden = has;
  for (const id of ["confirm","undo","restart"]) el(id).disabled = !!active;
  el("back").hidden = has || index === 0;            // 前の文の確定を取り消す（次の文をなぞり始めるまで）
  el("back").disabled = !!active;
  el("save").disabled = !!active || !session.attempts.length;
  el("confirm").textContent = index === stimuli.length-1 ? "確定して終了" :
    index === 1 ? "確定して試行へ" : "確定して次へ";
}"""

MULTI_FINISH = r"""  session.attempts.push(row);
  session.rev = (session.rev || 0) + 1;
  const origin = row.points[0];
  row.tap = !row.points.some(p => Math.hypot(p[0]-origin[0],p[1]-origin[1])>=0.25);   // ほとんど動いていない線（タップ）
  const prev = pieces[pieces.length-1];
  const dead = row.tap && row.points.length ? deadKey(row) : "";
  const bounce = row.tap && prev && row.start_s - prev.end_s < 0.1 && row.end_s - row.start_s < 0.1;   // 指の跳ね返り
  if (!row.points.length) {                     // 点が 1 つも記録できなかった線は、たまった線に入れない
    row.status = "retry";
    row.reason = "empty";
    row.decision_s = row.end_s;
  } else if (dead || bounce) {                  // 見た目だけのキーのタップ・跳ね返りは、線に入れない（記録には残す）
    row.status = "undone";
    row.reason = dead ? "key_" + dead : "bounce";
    row.decision_s = row.end_s;
  } else {
    row.status = "piece";
    row.reason = "";
    pieces.push(row);
  }
  if (dead === "del") {                         // 削除キー：最後の 1 本を消す
    if (pieces.length) decide("undo");
    else notice("消す線がありません。文の最初からなぞってください。");
    keep();
    controls();
    draw();
    return;
  }
  const msg = type === "up" ? "" : type === "multitouch" ? "別の指に替わったので、前の線はここまでです。" : "操作が中断されました。";
  notice(dead ? "このキーは使いません。続きからなぞれます。" :
    (msg ? msg + " " : "") + (pieces.length ? pieces.length + " 本。続きはそのままなぞれます。最後まで入力したら確定してください。" :
    "同じ文をなぞってください。"), !!msg && type !== "multitouch");
  el("count").textContent = pieces.length ? pieces.length + " 本" : "";
  keep();
  controls();
  draw();
}
function decide(kind) {                         // kind：""＝確定、"undo"＝最後の 1 本を消す、"restart"＝最初からやり直す、"back"＝前の文に戻る
  if (active) return;
  if (kind === "back") { reopen(); return; }
  if (!pieces.length) return;
  const now = Math.max(...pieces.map(r => r.end_s), sinceStart(performance.now()));
  dirty = true;
  session.rev = (session.rev || 0) + 1;
  el("saveNote").textContent = "";
  if (kind === "undo") {
    const row = pieces.pop();
    row.status = "undone";
    row.reason = "undo";
    row.decision_s = now;
    notice(pieces.length ? "最後の 1 本を消しました。続きからなぞってください。" : "線を消しました。文の最初からなぞってください。");
  } else if (kind === "restart") {
    for (const row of pieces) {
      row.status = "retry";
      row.reason = "restart";
      row.decision_s = now;
    }
    pieces = [];
    entry++;
    notice("同じ文を最初からなぞってください。前の線はやり直しとして残ります。");
  } else {
    for (const row of pieces) {
      row.status = "accepted";
      row.reason = "";
      row.decision_s = now;
    }
    index++;
    promptNext();
    keep();
    return;
  }
  el("count").textContent = pieces.length ? pieces.length + " 本" : "";
  keep();
  controls();
  draw();
}
function reopen() {                             // 前の文の確定を取り消して、その文の線を戻す
  if (!session || session.completed || pieces.length || index === 0) return;
  const id = stimuli[index-1][0];
  const back = session.attempts.filter(r => r.sentence_id === id && r.status === "accepted");
  if (!back.length) return;
  index--;
  promptNext();                                 // 前の文の表示に戻す（pieces と entry はここで空になる）
  for (const r of back) {
    r.status = "piece";
    r.decision_s = null;
    r.reopened = (r.reopened || 0) + 1;
  }
  pieces = back;
  entry = back[0].entry;
  dirty = true;
  session.rev = (session.rev || 0) + 1;
  el("count").textContent = pieces.length + " 本";
  notice("前の文に戻りました。続きをなぞるか、「最後の 1 本を消す」で直して、もう一度確定してください。");
  keep();
  controls();
  draw();
}"""

# キーボードを iPhone の日本語ローマ字キーボードの配置にする（本人の「キーボードを iPhone と同じ配置にしてほしい」。2026-12-15）：
#   2 段目は「a s d f g h j k l ー」の 10 キーで、半キーずらさない（a が q の真下）。3 段目は z〜m の 7 キーで 1.5 キーずらし、左右にシフト・削除のキー
#   （押しても何も起きない。見た目だけ）。横は 10 キー分（これまでは 10.5）。キーの縦横比（段の間隔 ÷ キーの間隔）は 1.35 のまま。
#   文字は小文字、色は iPhone のライトモードに寄せる。記録の layout は "iphone-ja-v1"（座標は、これまでと同じく、キーの中心が整数になる単位。
#   2 段目のキーの中心の x が 0.5 小さい）。モデルに読ませるときは、llm/onestroke.py の iphone_to_v1 で学習の配置（qwerty-v1）の座標に直す。
# 寸法は、本人の iPhone の画面写真（ダークモード、横 1320 px。横いっぱいの形と、片手（右寄せ）の形）から測った（2026-12-15）：
#   横いっぱい：キーの間隔 130・キーの幅 110・左右の余白 20（キーの枠の左端 ox は 10）。片手（右寄せ）：間隔 96・幅 78・q の左端 366（ox 357）。
#   どちらも、段の間隔 168・キーの高さ 134（＝56 px・44.7 px。iPhone のキーの高さは機種で変わらないので、縦は px で固定し、横は画面の幅に比例させる）。
#   3 段目のシフト・削除、4 段目の「123」「空白（あ）」「改行」、片手の形の矢印は、写真の位置に描くだけ（押しても何も起きない。なぞった点はそのまま記録する）。
#   片手（左寄せ）は、右寄せの形を左に寄せたもの（写真はない。キーの並びは同じ）。
#   記録する座標は、これまでと同じく「キーの中心が整数」の単位（x はキーの間隔、y は段の間隔で割る）。形は canvas の mode と note.kb_mode に残す。
MULTI_KEYS = r"""  const k = KB[g.mode] || KB.full, u = g.unit;
  const box = (x0,x1,top,label,small) => {                 // 写真の座標（横 1320 の単位）で、キーを 1 つ描く
    ctx.fillStyle = "#464646";
    ctx.beginPath();
    if (ctx.roundRect) ctx.roundRect(x0*u, top, (x1-x0)*u, KEYH, 8);
    else ctx.rect(x0*u, top, (x1-x0)*u, KEYH);
    ctx.fill();
    ctx.fillStyle = small ? "#8e8e8e" : "#ffffff";
    ctx.font = (small ? "400 15px" : "400 " + Math.round(KEYH*0.56) + "px") + " -apple-system, sans-serif";
    if (small) ctx.fillText(label, x1*u - 16, top + KEYH - 12);
    else ctx.fillText(label, (x0+x1)/2*u, top + KEYH/2);
  };
  rows.forEach((letters,r) => {
    [...letters].forEach((letter,c) => {
      const cx = k.ox + (c + offsets[r] + 0.5) * k.pitch;
      box(cx - k.keyw/2, cx + k.keyw/2, TOP + r*ROW, letter === "-" ? "−" : letter);
    });
  });
  box(k.shift[0], k.shift[1], TOP + 2*ROW, "⇧");
  box(k.del[0], k.del[1], TOP + 2*ROW, "⌫");
  for (const [x0,x1,label] of k.bottom) {
    box(x0, x1, TOP + 3*ROW, label === "あ" ? "" : label);
    if (label === "あ") box(x0, x1, TOP + 3*ROW, "あ", true);
  }
  if (k.chev) {
    ctx.fillStyle = "#6e6e6e";
    ctx.font = "300 40px -apple-system, sans-serif";
    ctx.fillText(k.chev[1], k.chev[0]*u, TOP + 1.5*ROW + KEYH/2);
  }
  ctx.font = "400 " + Math.round(KEYH*0.56) + "px -apple-system, sans-serif";"""

MULTI_CONSTS = r"""const rows = ["qwertyuiop","asdfghjkl-","zxcvbnm"], offsets = [0,0,1.5];   // iPhone の日本語ローマ字キーボードの配置
const cols = 10, aspect = 1.35;
const layout = "iphone-ja-v1";
// 本人の iPhone の画面写真（横 1320 px）から測った寸法（横 1320 の単位）。ox はキーの枠（間隔ぶんの幅）の左端
const KB = {
  full:  {ox:10,  pitch:130, keyw:110, shift:[20,170],  del:[1150,1300], bottom:[[20,325,"123"],[344,975,"あ"],[994,1300,"⏎"]]},
  right: {ox:357, pitch:96,  keyw:78,  shift:[366,473], del:[1201,1308], bottom:[[366,588,"123"],[606,1068,"あ"],[1086,1308,"⏎"]], chev:[100,"‹"]},
  left:  {ox:3,   pitch:96,  keyw:78,  shift:[12,119],  del:[847,954],   bottom:[[12,234,"123"],[252,714,"あ"],[732,954,"⏎"]],    chev:[1220,"›"]}};
const ROW = 56, KEYH = 134/3, TOP = 17/3;      // 段の間隔・キーの高さ・1 段目の上の余白（px。写真の 168・134・17 を 3 で割った値）
let kbMode = "full";                           // キーボードの形（始める前に選ぶ。横いっぱい・片手（右寄せ）・片手（左寄せ））"""

MULTI_GEOMETRY = r"""function geometry(rect) {
  const k = KB[kbMode], unit = rect.width / 1320;
  const keyW = k.pitch * unit, keyH = ROW;
  return {layout, cols, aspect:keyH/keyW, cssW:rect.width, cssH:rect.height, keyW, keyH, ox:k.ox*unit, oy:0, mode:kbMode, unit};
}"""

MULTI_KB_FIELD = ("<fieldset><legend>キーボードの形（ふだん使っている iPhone のキーボードと同じもの）</legend>\n"
                  "<label><input type=\"radio\" name=\"kbmode\" value=\"full\" checked> 横いっぱい</label>\n"
                  "<label><input type=\"radio\" name=\"kbmode\" value=\"right\"> 片手（右寄せ）</label>\n"
                  "<label><input type=\"radio\" name=\"kbmode\" value=\"left\"> 片手（左寄せ）</label>\n</fieldset>\n")

MULTI_JS = r"""
/* ==== ここから追加（build_onestroke_pilot.py --collect --multi）：キーボードの形 ====
   始める前に選んだ形（横いっぱい・片手）を、選んだときに kbMode に入れる（最初の描画より前に決まるように）。記録の note にも残す。 */
const pickKb = () => {                          // 選ばれている形を読む（始めたあとは変えない）
  const r = document.querySelector('input[name="kbmode"]:checked');
  if (r && !session && KB[r.value]) kbMode = r.value;
};
for (const r of document.querySelectorAll('input[name="kbmode"]')) r.addEventListener("change",pickKb);
document.addEventListener("click",ev => { if (ev.target === el("start")) pickKb(); },true);   // 始めるボタンの処理より先に読む
el("start").addEventListener("click",() => { if (session && session.note && !session.note.kb_mode) session.note.kb_mode = kbMode; });
pickKb();                                       // 読み込み直しで、ブラウザが前の選択を残したとき

/* 見た目だけのキー（シフト・削除・4 段目）の上のタップか。写真の座標（横 1320 の単位）に直して調べる。 */
function deadKey(row) {
  const k = KB[row.canvas.mode] || KB.full, p = row.points[0];
  const u = ((p[0] + 0.5) * row.canvas.keyW + row.canvas.ox) / row.canvas.unit, r = Math.floor(p[1] + 0.5);
  if (r >= 3) return "row4";
  if (r === 2 && u >= k.shift[0] - 10 && u <= k.shift[1] + 10) return "shift";
  if (r === 2 && u >= k.del[0] - 10 && u <= k.del[1] + 10) return "del";
  return "";
}

/* 記録の控え：線が終わるたび・ボタンを押すたびに、この端末のブラウザ（localStorage）に全体を残す。Mac に全部届いたら消す。
   次に開いたとき（同じ住所のサーバーなら）、残っている控えを送る。古い送信で新しい記録を上書きしないよう、サーバーは線の数が減る送信を断る。 */
const KEEP = "nazori-keep-";
function keep() {
  if (!session || !session.attempts.length) return;
  try { localStorage.setItem(KEEP + session.session_id, JSON.stringify(session)); } catch { /* 容量切れなど：控えなしで続ける */ }
}
function unkeep(s) {
  try { if (s) localStorage.removeItem(KEEP + s.session_id); } catch { /* 使えないときは何もしない */ }
}
(async () => {
  let keys = [];
  try { keys = Object.keys(localStorage).filter(k => k.startsWith(KEEP)); } catch { return; }
  if (!keys.length || !KEY) return;
  let ok = 0, ng = 0;
  for (const k of keys) {
    if (session && k === KEEP + session.session_id) continue;       // いまの記録は、ふだんの送り方に任せる
    try {
      const res = await fetch("/api/pilot?seq=" + (1000000000 + Math.floor(Date.now() / 1000) % 1000000000),
        {method:"POST",cache:"no-store",headers:{"content-type":"application/json","x-key":KEY},body:localStorage.getItem(k)});
      if (res.ok) { localStorage.removeItem(k); ok++; } else ng++;
    } catch { ng++; }
  }
  if (ok) el("keepNote").textContent = "前に送れていなかった記録 " + ok + " 回分を、Mac に送りました。";
  if (ng) el("keepNote").textContent += " 送れていない記録が " + ng + " 回分、この端末に残っています（次に開いたときに、また送ります）。";
})();
"""

MULTI_EDITS: list[tuple[str, str]] = [
    ("<title>一筆で一文：データ収集 ｜ 日本語なぞり入力</title>", "<title>続けてなぞる一文：データ収集 ｜ 日本語なぞり入力</title>"),
    ("function geometry(rect) {\n  const keyW = rect.width / cols, keyH = keyW * aspect;\n"
     "  return {layout, cols, aspect, cssW:rect.width, cssH:rect.height, keyW, keyH};\n}", MULTI_GEOMETRY),
    ("  const x = (ev.clientX-rect.left)/row.canvas.keyW - 0.5;\n  const y = (ev.clientY-rect.top)/row.canvas.keyH - 0.5;",
     "  const x = (ev.clientX-rect.left-row.canvas.ox)/row.canvas.keyW - 0.5;     // キーの中心が整数になる単位（キーの枠の左端 ox を引く）\n"
     "  const y = (ev.clientY-rect.top-row.canvas.oy)/row.canvas.keyH - 0.5;"),
    ("<label><input type=\"radio\" name=\"finger\" value=\"other\"> その他</label>\n</fieldset>\n",
     "<label><input type=\"radio\" name=\"finger\" value=\"other\"> その他</label>\n</fieldset>\n" + MULTI_KB_FIELD),
    ("const rows = [\"qwertyuiop\",\"asdfghjkl-\",\"zxcvbnm\"], offsets = [0,0.5,1.5];\nconst cols = 10.5, aspect = 1.35;\nconst layout = \"qwerty-v1\";",
     MULTI_CONSTS),
    ("aspect-ratio:10.5/4.05;", "aspect-ratio:auto;height:224px;"),
    ("  ctx.fillStyle = \"#dae3e6\";\n  ctx.fillRect(0,0,g.cssW,g.cssH);", "  ctx.fillStyle = \"#232323\";\n  ctx.fillRect(0,0,g.cssW,g.cssH);"),
    ("  ctx.font = \"500 \" + Math.round(W * 0.46) + \"px -apple-system, sans-serif\";",
     "  ctx.font = \"400 \" + Math.round(KEYH * 0.56) + \"px -apple-system, sans-serif\";"),
    ("  rows.forEach((letters,r) => {\n    [...letters].forEach((letter,c) => {\n      const x = (c + offsets[r]) * W, y = r * H;\n"
     "      ctx.fillStyle = \"#ffffff\";\n      ctx.beginPath();\n"
     "      if (ctx.roundRect) ctx.roundRect(x+gap, y+gap, W-2*gap, H-2*gap, W*0.12);\n      else ctx.rect(x+gap,y+gap,W-2*gap,H-2*gap);\n"
     "      ctx.fill();\n      ctx.fillStyle = \"#18333b\";\n"
     "      ctx.fillText(letter === \"-\" ? \"ー\" : letter.toUpperCase(),x+W/2,y+H/2);\n    });\n  });",
     MULTI_KEYS),
    ("#saveNote {margin-top:6px}\n", "#saveNote {margin-top:6px}\n" + MULTI_CSS),
    ("<h1>一筆で一文</h1>", "<h1>続けてなぞる一文</h1>"),
    ("<p>スマホのキーボードで、指を離さずに一文をなぞります。練習の 2 文のあと、",
     "<p>スマホのキーボードで、一文をなるべく指を離さずになぞります。途中で指が離れても、続きからなぞれます。練習の 2 文のあと、"),
    ("<li>最初のキーに指を置き、最後までひと続きになぞります。パソコンではマウスをドラッグします。</li>",
     "<li>最初のキーに指を置き、なるべくひと続きになぞります。パソコンではマウスをドラッグします。</li>"),
    ("<li>指を離して線を確認し、確定します。途中で離れたら、その文の最初からやり直せます。</li>",
     "<li>途中で指が離れたら、そのまま続きからなぞってください（最初からやり直す必要はありません）。"
     "間違えた所は「最後の 1 本を消す」で消せます。最後まで入力したら「確定して次へ」を押します。</li>"),
    ("aria-label=\"ローマ字キーボード。1本の指で一文の最初から最後までなぞってください。\"",
     "aria-label=\"ローマ字キーボード。1本の指で一文をなぞってください。途中で離れても、続きからなぞれます。\""),
    ("<button class=\"cta full\" id=\"confirm\">この線で確定</button>\n<button id=\"cut\">途中で離れた</button><button id=\"again\">ほかの理由で再入力</button>",
     "<button class=\"cta full\" id=\"confirm\">確定して次へ</button>\n<button id=\"undo\">最後の 1 本を消す</button><button id=\"restart\">最初からやり直す</button>"),
    ("<p class=\"sub\">なぞり終わると確定ボタンが表示されます。</p>", "<p class=\"sub\">なぞると、確定のボタンが表示されます。</p>"
     "<button id=\"back\" class=\"export\" hidden>前の文に戻る（確定を取り消す）</button>"),
    ("<div>試行の総数<b id=\"trials\"></b></div>\n<div>やり直し<b id=\"retried\"></b></div>",
     "<div>線の総数<b id=\"trials\"></b></div>\n<div>消した・やり直した線<b id=\"retried\"></b></div>"),
    ("let active = null, pending = null, dirty = false;\n",
     "let active = null, pending = null, dirty = false;\n"
     "let pieces = [], entry = 1;                       // 続けてなぞる形：今の文の、消していない線と、何回目の入力か（やり直すと増える）\n"),
    # 線の描き方：今の文のたまった線を全部描く（前の線は薄く）
    ("  const points = (active?.row || pending)?.points;\n  if (!points?.length) return;\n"
     "  const xy = p => [(p[0]+0.5)*W,(p[1]+0.5)*H];\n  ctx.lineCap = ctx.lineJoin = \"round\";\n"
     "  ctx.strokeStyle = \"rgba(0,122,106,0.58)\";\n  ctx.lineWidth = Math.max(3, W * 0.12);\n  ctx.beginPath();\n"
     "  ctx.moveTo(...xy(points[0]));\n  for (const p of points) ctx.lineTo(...xy(p));\n  ctx.stroke();\n"
     "  ctx.fillStyle = \"#d05721\";\n  ctx.beginPath();\n  ctx.arc(...xy(points[points.length-1]),W * 0.15,0,2*Math.PI);\n  ctx.fill();\n}",
     MULTI_DRAW),
    ("function controls() {\n  el(\"review\").hidden = !pending;\n  el(\"guide\").hidden = !!pending;\n"
     "  el(\"save\").disabled = !!active || !session.attempts.length;\n"
     "  el(\"confirm\").textContent = index === stimuli.length-1 ? \"この線で確定して終了\" :\n"
     "    index === 1 ? \"この線で確定して試行へ\" : \"この線で確定して次へ\";\n}",
     MULTI_CONTROLS),
    ("  const finished = index === stimuli.length;\n  session.completed = finished;\n",
     "  pieces = [];\n  entry = 1;\n  const finished = index === stimuli.length;\n  session.completed = finished;\n"),
    ("    el(\"retried\").textContent = trial.filter(t => t.status === \"retry\").length + \" 回\";",
     "    el(\"retried\").textContent = trial.filter(t => t.status === \"retry\" || t.status === \"undone\").length + \" 本\";"),
    ("    el(\"trials\").textContent = trial.length + \" 回\";", "    el(\"trials\").textContent = trial.length + \" 本\";"),
    ("  el(\"count\").textContent = \"1 回目\";\n", "  el(\"count\").textContent = \"\";\n"),
    ("  el(\"stage\").textContent = practice ? \"練習\" : \"一筆入力\";", "  el(\"stage\").textContent = practice ? \"練習\" : \"本番\";"),
    ("  notice(practice ? \"指を置くと記録が始まります。一文をひと続きでなぞってください。\" :\n"
     "    \"読みを確認し、最後の文字まで指を離さずになぞってください。\");",
     "  notice(practice ? \"指を置くと記録が始まります。なるべく続けてなぞってください（離れたら続きから）。\" :\n"
     "    \"読みを確認して、最後の文字までなぞってください。離れても続きからなぞれます。\");"),
    ("session = {schema:\"nazori-one-stroke-v1\",session_id:id,pid,layout,completed:false,attempts:[]};",
     "session = {schema:\"nazori-one-stroke-v2\",session_id:id,pid,layout,completed:false,attempts:[],rev:0};"),
    ("  if (!session || session.completed || pending || active || !ev.isPrimary || ev.button !== 0) return;",
     "  if (!session || session.completed || active || ev.button !== 0) return;             // どの指でも始められる（別の指が触れたままでも）"),
    ("  const rect = canvas.getBoundingClientRect(), t0 = timeOf(ev);",
     "  const t0 = timeOf(ev);\n  notice(\"記録中です。離れても続きからなぞれます。\");\n"
     "  const rect = canvas.getBoundingClientRect();                       // 説明文を変えたあとで測る（位置が動いても座標がずれないように）"),
    ("window.addEventListener(\"pointerdown\", ev => {\n  if (active && ev.pointerId !== active.id) {\n    ev.preventDefault();\n"
     "    ev.stopPropagation();\n    finish(\"multitouch\",ev);\n  }\n},true);",
     "window.addEventListener(\"pointerdown\", ev => {     // 別の指がキーボードに触れたら、前の線を終え、そのまま新しい線を begin で始める\n"
     "  if (active && ev.pointerId !== active.id && ev.target === canvas) finish(\"multitouch\",ev);\n},true);"),
    ("<p id=\"preflight\" role=\"status\"></p>\n", "<p id=\"preflight\" role=\"status\"></p>\n<p id=\"keepNote\" class=\"sub\" role=\"status\"></p>\n"),
    ("<li>記録するのは、参加者 ID、なぞる指、指の軌跡と時刻、端末の種類（ブラウザの情報）です。名前やメールアドレスは記録しません。</li>",
     "<li>記録するのは、参加者 ID、なぞる指、指の軌跡と時刻、端末の種類（ブラウザの情報）です。名前やメールアドレスは記録しません。"
     "送れなかったときのために、この端末のブラウザに控えを残し、届いたら消します。</li>"),
    ("    length_group,surface,reading,attempt,pointer_type:ev.pointerType,points:[],",
     "    length_group,surface,reading,attempt,entry,piece:pieces.length+1,pointer_type:ev.pointerType,points:[],"),
    ("  notice(\"記録中です。文の最後で指を離してください。\");", "  notice(\"記録中です。離れても続きからなぞれます。\");"),
]
# finish の後半（確認を出す所）と decide は、まとめて置き換える（下の build で、範囲の両端の文字列が 1 回だけあることを確かめる）
MULTI_FINISH_FROM = "  session.attempts.push(row);\n  const origin = row.points[0];\n"
MULTI_FINISH_TO = "\ncanvas.addEventListener(\"contextmenu\", e => e.preventDefault());"
MULTI_TAIL_EDITS: list[tuple[str, str]] = [
    ("function sentState() {                  // 今の記録が全部届いているときの表示\n",
     "function sentState() {                  // 今の記録が全部届いているときの表示\n  unkeep(session);                        // 届いたので、端末の控えを消す\n"),
    ("el(\"confirm\").onclick = () => decide(\"\");\nel(\"cut\").onclick = () => decide(\"cut\");\nel(\"again\").onclick = () => decide(\"manual\");",
     "el(\"confirm\").onclick = () => decide(\"\");\nel(\"undo\").onclick = () => decide(\"undo\");\nel(\"restart\").onclick = () => decide(\"restart\");\n"
     "el(\"back\").onclick = () => decide(\"back\");"),
    ("  return session.attempts.length + \":\" + (last ? last.status : \"\") + \":\" + session.completed;",
     "  return session.attempts.length + \":\" + (last ? last.status : \"\") + \":\" + session.completed + \":\" + (session.rev || 0);"),
    ("for (const id of [\"confirm\",\"cut\",\"again\",\"resend\"]) el(id).addEventListener(\"click\",() => { sync(); });",
     "for (const id of [\"confirm\",\"undo\",\"restart\",\"back\",\"resend\"]) el(id).addEventListener(\"click\",() => { sync(); });"),
    ("page:\"onestroke_collect+sync-v3\"", "page:\"onestroke_collect_multi+sync-v3\""),
]


def build_multi(text: str) -> str:
    """収集用の画面（build(..., collect=True) の結果）を、続けてなぞる形に置き換える。"""
    for old, new in MULTI_EDITS:
        if text.count(old) != 1:
            raise SystemExit(f"続けてなぞる形に置き換える元の文字列が {text.count(old)} 回ある（1 回のはず）: {old[:50]!r}")
        text = text.replace(old, new)
    if text.count(MULTI_FINISH_FROM) != 1 or text.count(MULTI_FINISH_TO) != 1:
        raise SystemExit("finish・decide の範囲が見つからない")
    a = text.index(MULTI_FINISH_FROM)
    b = text.index(MULTI_FINISH_TO)
    if not a < b:
        raise SystemExit("finish・decide の範囲の順が違う")
    text = text[:a] + MULTI_FINISH + text[b:]
    for old, new in MULTI_TAIL_EDITS:
        n = text.count(old)
        if n != 1:
            raise SystemExit(f"続けてなぞる形に置き換える元の文字列が {n} 回ある（1 回のはず）: {old[:50]!r}")
        text = text.replace(old, new)
    end = "</script>\n</body>"
    if text.count(end) != 1:
        raise SystemExit("スクリプトの終わりが見つからない")
    text = text.replace(end, MULTI_JS + end)
    for gone in ("pending = row", "decide(\"cut\")", "\"nazori-one-stroke-v1\"", "el(\"cut\")", "el(\"again\")", "qwerty-v1", "letter.toUpperCase()", "!ev.isPrimary", "ev.stopPropagation();\n    finish("):
        if gone in text:
            raise SystemExit(f"置き換え漏れ: {gone!r} が残っている")
    return text


def build(src: Path, set_name: str = "", collect: bool = False) -> str:
    raw = src.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    if sha != SRC_SHA256:
        raise SystemExit(f"元のファイルが、想定した版と違う（sha256 {sha[:12]}…、想定 {SRC_SHA256[:12]}…）。中身を読み直してから、SRC_SHA256 を直す")
    text = raw.decode("utf-8")
    for old, new in EDITS:
        if text.count(old) != 1:
            raise SystemExit(f"置き換える元の文字列が {text.count(old)} 回ある（1 回のはず）: {old[:40]!r}")
        text = text.replace(old, new)
    if set_name:                                          # 別の組：文の並びだけを替え、記録の note に組の名前を足す
        import json
        stim = load_stimuli(HERE / "pilot" / f"stimuli_{set_name}.json")
        a = text.index(STIM_OPEN) + len(STIM_OPEN)
        b = text.index("\n</script>", a)
        text = text[:a] + json.dumps(stim, ensure_ascii=False, separators=(",", ":")) + text[b:]
        old = 'page:"onestroke_pilot+sync-v3"'
        if text.count(old) != 1:
            raise SystemExit("記録の note の場所が見つからない")
        text = text.replace(old, f'page:"onestroke_pilot+sync-v3",set:"{set_name}"')
        text = text.replace("<title>一筆で一文 ｜ 日本語なぞり入力</title>", f"<title>一筆で一文（{set_name}） ｜ 日本語なぞり入力</title>")
    if collect:                                           # 収集用：文はサーバーから受け取る（練習の 2 文だけを画面に置く）
        import json
        if set_name:
            raise SystemExit("--collect と --set は一緒に使えない")
        a = text.index(STIM_OPEN) + len(STIM_OPEN)
        b = text.index("\n</script>", a)
        text = text[:a] + json.dumps(COLLECT_PRACTICE, ensure_ascii=False, separators=(",", ":")) + text[b:]
        for old, new in COLLECT_EDITS:
            if text.count(old) != 1:
                raise SystemExit(f"収集用に置き換える元の文字列が {text.count(old)} 回ある（1 回のはず）: {old[:40]!r}")
            text = text.replace(old, new)
        old = "\n</script>\n</body>"
        if text.count(old) != 1:
            raise SystemExit("スクリプトの終わりが見つからない")
        text = text.replace(old, ADD_JS_COLLECT + "</script>\n</body>")
    return text


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", type=Path, help="元の画面（Codex の nazori-one-stroke/pilot/index.html）")
    ap.add_argument("--check", action="store_true", help="作らずに、今ある pilot/onestroke_pilot.html と同じかを確かめる")
    ap.add_argument("--set", default="", help="別の組（例 set2）。文を pilot/stimuli_<組>.json に替えて pilot/onestroke_pilot_<組>.html を作る")
    ap.add_argument("--collect", action="store_true", help="収集用の画面 pilot/onestroke_collect.html を作る（文をサーバーから受け取る）")
    ap.add_argument("--multi", action="store_true",
                    help="（--collect と一緒に）続けてなぞる収集の画面 pilot/onestroke_collect_multi.html を作る：指を離しても文は終わらない（2026-12-15）")
    args = ap.parse_args()
    if args.multi and not args.collect:
        raise SystemExit("--multi は --collect と一緒に使う")
    if args.set and not all(c.isalnum() for c in args.set):
        raise SystemExit("--set は英数字だけ")
    global OUT
    if args.set:
        OUT = HERE / "pilot" / f"onestroke_pilot_{args.set}.html"
    if args.collect:
        OUT = HERE / "pilot" / "onestroke_collect.html"
    text = build(args.src, args.set, args.collect)
    if args.multi:
        OUT = HERE / "pilot" / "onestroke_collect_multi.html"
        text = build_multi(text)
    if args.check:
        same = OUT.is_file() and OUT.read_text(encoding="utf-8") == text
        print("同じ" if same else "違う（または、まだ作っていない）", OUT)
        return 0 if same else 1
    if OUT.exists():
        raise SystemExit(f"すでにある: {OUT}（作り直すなら、消すか名前を変えてから）")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(text, encoding="utf-8")
    print(f"作った: {OUT}（{len(text.encode('utf-8'))} バイト、元の sha256 {SRC_SHA256[:12]}…）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
