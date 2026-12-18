// なぞり入力の共通部品：QWERTY キーボードの描画、なぞりの記録、API 呼び出し。
//
// キー配置は学習と同じ（qwerty-v1）:
//   1段目 q..p（ずれ 0）、2段目 a..l と長音 "-"（ずれ 0.5）、3段目 z..m（ずれ 1.5）
// 座標はキー単位に直して送る： x = px / キー幅 - 0.5、y = py / 段の高さ - 0.5
// （キー中心が整数になる。common/keyboard.py の key_positions と一致）
// onGesture(points, px, touch, pointerType, t0, endType) の t0 は、なぞりを始めた時刻（ミリ秒。文章モードで間の時間を測る）。
// 各点について、ポインターイベントの圧力・接触範囲の幅・高さも記録する（touch）。
// 圧力を測れない端末は、仕様どおり押している間ずっと 0.5 を返す（今の iPhone など）。

const ROWS = ["qwertyuiop", "asdfghjkl-", "zxcvbnm"];
const OFFSETS = [0, 0.5, 1.5];
const COLS = 10.5;            // 2段目の右端（"-" の右端）までの幅
const KEY_ASPECT = 1.35;      // キーの高さ ÷ 幅（スマホのキーボードに近い縦長）

const NAZORI = {
  key: new URLSearchParams(location.search).get("key") || "",

  async api(path, body) {
    const opt = body === undefined
      ? { headers: { "x-key": this.key } }
      : { method: "POST", headers: { "x-key": this.key, "content-type": "application/json" }, body: JSON.stringify(body) };
    const res = await fetch(path, opt);
    if (!res.ok) {
      let msg = res.status + "";
      try { msg = (await res.json()).detail || msg; } catch (e) { /* 本文なし */ }
      throw new Error(msg);
    }
    return res.json();
  },

  device() {
    return {
      ua: navigator.userAgent, dpr: window.devicePixelRatio,
      screen: [screen.width, screen.height], touch: navigator.maxTouchPoints || 0,
    };
  },
};

// 文節の途中で指が離れたなぞりを見つける（サーバーが --check_cut のときだけ、文節に checks が付く）。
// checks は綴りごとの [最初のキーの x, y, 最後のキーの x, y, キーの中心を結んだ長さ]。どれか 1 つの綴りに合えば問題なし。
// 返り値は理由：""（問題なし）／"start"（始点が遠い）／"end"（終点が遠い）／"short"（軌跡が短すぎる）。
// 基準は llm/check_real_sentences.py と同じ（2.0 キー幅、0.6 倍）。
NAZORI.cutReason = function (points, checks, tol = 2.0, minRatio = 0.6) {
  if (!checks || !checks.length || points.length < 2) return "";
  let len = 0;
  for (let i = 1; i < points.length; i++) len += Math.hypot(points[i][0] - points[i - 1][0], points[i][1] - points[i - 1][1]);
  const a = points[0], b = points[points.length - 1];
  let first = "";
  for (const [x0, y0, x1, y1, ideal] of checks) {
    const r = Math.hypot(a[0] - x0, a[1] - y0) > tol ? "start"
      : Math.hypot(b[0] - x1, b[1] - y1) > tol ? "end"
      : (ideal > 1e-6 && len / ideal < minRatio) ? "short" : "";
    if (r === "") return "";
    first = first || r;
  }
  return first;
};

class GestureKeyboard {
  constructor(canvas, onGesture) {
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d");
    this.onGesture = onGesture;
    this.enabled = true;
    this.drawing = false;
    this.px = [];
    this.points = [];
    this.touch = [];
    this.pointerType = "";
    this.layout();
    window.addEventListener("resize", () => { this.layout(); this.redraw(); });
    canvas.addEventListener("pointerdown", (e) => this.down(e));
    canvas.addEventListener("pointermove", (e) => this.move(e));
    canvas.addEventListener("pointerup", (e) => this.up(e));
    canvas.addEventListener("pointercancel", (e) => this.up(e));
    canvas.addEventListener("contextmenu", (e) => e.preventDefault());
  }

  layout() {
    const w = this.canvas.parentElement.clientWidth;
    this.W = w / COLS;
    this.H = this.W * KEY_ASPECT;
    this.cssW = w;
    this.cssH = this.H * 3;
    const dpr = window.devicePixelRatio || 1;
    this.canvas.style.width = this.cssW + "px";
    this.canvas.style.height = this.cssH + "px";
    this.canvas.width = Math.round(this.cssW * dpr);
    this.canvas.height = Math.round(this.cssH * dpr);
    this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    this.redraw();
  }

  geometry() {
    return { layout: "qwerty-v1", cssW: this.cssW, cssH: this.cssH, keyW: this.W, keyH: this.H, cols: COLS, aspect: KEY_ASPECT };
  }

  redraw() {
    const c = this.ctx, W = this.W, H = this.H, g = W * 0.07;
    c.clearRect(0, 0, this.cssW, this.cssH);
    c.fillStyle = "#e6e5e1";
    c.fillRect(0, 0, this.cssW, this.cssH);
    c.textAlign = "center";
    c.textBaseline = "middle";
    c.font = `${Math.round(W * 0.48)}px -apple-system, "Hiragino Sans", sans-serif`;
    ROWS.forEach((row, r) => {
      [...row].forEach((ch, k) => {
        const x = (k + OFFSETS[r]) * W, y = r * H;
        c.fillStyle = "#ffffff";
        c.strokeStyle = "#cfcec8";
        c.lineWidth = 1;
        c.beginPath();
        c.roundRect(x + g, y + g, W - 2 * g, H - 2 * g, W * 0.12);
        c.fill();
        c.stroke();
        c.fillStyle = "#0b0b0b";
        c.fillText(ch === "-" ? "ー" : ch, x + W / 2, y + H / 2);
      });
    });
    if (this.px.length > 1) {
      c.strokeStyle = "rgba(235, 104, 52, 0.85)";
      c.lineWidth = Math.max(3, W * 0.12);
      c.lineCap = "round";
      c.lineJoin = "round";
      c.beginPath();
      c.moveTo(this.px[0][0], this.px[0][1]);
      for (const p of this.px) c.lineTo(p[0], p[1]);
      c.stroke();
    }
  }

  clear() { this.px = []; this.points = []; this.touch = []; this.redraw(); }

  add(ev) {
    const rect = this.canvas.getBoundingClientRect();
    const x = ev.clientX - rect.left, y = ev.clientY - rect.top;
    const t = (ev.timeStamp - this.t0) / 1000;
    const last = this.points[this.points.length - 1];
    if (last && t <= last[2]) return;                // 時刻が戻る点は捨てる
    this.px.push([+x.toFixed(1), +y.toFixed(1)]);
    this.points.push([+(x / this.W - 0.5).toFixed(4), +(y / this.H - 0.5).toFixed(4), +t.toFixed(4)]);
    // 圧力（0〜1）と接触範囲の幅・高さ（CSS ピクセル）。points と同じ順番・同じ数
    this.touch.push([+(ev.pressure ?? 0).toFixed(3), +(ev.width ?? 0).toFixed(2), +(ev.height ?? 0).toFixed(2)]);
  }

  down(e) {
    if (!this.enabled || !e.isPrimary) return;
    e.preventDefault();
    try { this.canvas.setPointerCapture(e.pointerId); } catch (err) { /* 取得できなくても記録は続ける */ }
    this.px = []; this.points = []; this.touch = [];
    this.pointerType = e.pointerType || "";
    this.t0 = e.timeStamp;
    this.drawing = true;
    this.add(e);
    this.redraw();
  }

  move(e) {
    if (!this.drawing) return;
    const evs = e.getCoalescedEvents ? e.getCoalescedEvents() : [e];
    for (const ev of (evs.length ? evs : [e])) this.add(ev);
    this.redraw();
  }

  up(e) {
    if (!this.drawing) return;
    this.drawing = false;
    this.add(e);
    this.redraw();
    // 最後の引数は終わり方：指を離した（up）か、ブラウザが打ち切った（cancel）か
    if (this.points.length >= 2) this.onGesture(this.points.slice(), this.px.slice(), this.touch.slice(), this.pointerType, this.t0, e.type === "pointercancel" ? "cancel" : "up");
  }
}
