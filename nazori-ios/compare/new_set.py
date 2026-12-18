"""確かめ直し用の新しい 100 文を作る（1 回だけ）→ new_sentences.json。 ~/venvs/nazori/bin/python new_set.py
cor 50 文：取り置きの文（sentences_test.jsonl）のうち、これまでの収集（40 文・eval2・pool）に入っていないもの。無作為の順（種 20261216）に、
  読みの間違いと内容の向かない文を飛ばして、最小対の語を含む文 25・一般の文 25。 day 50 文：連絡やメモのような日常の文を、どちらの読みも試す前に書いた。"""
import json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; NAZORI = HERE.parents[1] / "nazori"
sys.path[:0] = [str(NAZORI / "webapp"), str(NAZORI / "common")]
import build_sentences as bs, build_sentences_eval2 as b2
from kana_romaji import kana_to_romaji
SKIP = {35946: "読み（アメリカ人）", 60192: "内容", 124803: "内容", 97041: "読み（日曜日）", 98276: "読み（箱）", 79112: "読み（言うと）", 113308: "読み（お父さん）", 90903: "読み（何軒か）"}
DAY = """今から家を出るので少し待ってて|いまからいえをでるのですこしまってて
電車が遅れていて間に合わないかも|でんしゃがおくれていてまにあわないかも
帰りに牛乳と卵を買ってきて|かえりにぎゅうにゅうとたまごをかってきて
明日の会議は三時に変更になりました|あしたのかいぎはさんじにへんこうになりました
資料を送ったので確認をお願いします|しりょうをおくったのでかくにんをおねがいします
昨日はごちそうさまでした|きのうはごちそうさまでした
週末に映画を見に行きませんか|しゅうまつにえいがをみにいきませんか
雨が降りそうだから傘を持って行ってね|あめがふりそうだからかさをもっていってね
今日の晩ご飯はカレーにしよう|きょうのばんごはんはかれーにしよう
レポートの締め切りはいつだっけ|れぽーとのしめきりはいつだっけ
写真をあとでまとめて送るね|しゃしんをあとでまとめておくるね
体調が悪いので今日は休みます|たいちょうがわるいのできょうはやすみます
忘れ物をしたので取りに戻ります|わすれものをしたのでとりにもどります
来週の水曜日は空いていますか|らいしゅうのすいようびはあいていますか
新しいアプリがすごく便利だった|あたらしいあぷりがすごくべんりだった
駅前のカフェで待ち合わせしよう|えきまえのかふぇでまちあわせしよう
洗濯物を取り込んでおいてください|せんたくものをとりこんでおいてください
さっきの話をもう一度教えて|さっきのはなしをもういちどおしえて
お土産を買うのを忘れてしまった|おみやげをかうのをわすれてしまった
夏休みは北海道に旅行する予定です|なつやすみはほっかいどうにりょこうするよていです
充電器を貸してもらえませんか|じゅうでんきをかしてもらえませんか
部屋の電気を消してから寝てね|へやのでんきをけしてからねてね
バイトが終わったら連絡します|ばいとがおわったられんらくします
テストの範囲が思ったより広い|てすとのはんいがおもったよりひろい
遅くなってすみませんでした|おそくなってすみませんでした
今度の誕生日に何が欲しい|こんどのたんじょうびになにがほしい
コンビニでおにぎりを買った|こんびにでおにぎりをかった
予約した時間に間に合いそうです|よやくしたじかんにまにあいそうです
病院の受付は何時からですか|びょういんのうけつけはなんじからですか
風が強いので窓を閉めておいた|かぜがつよいのでまどをしめておいた
先生に質問したいことがあります|せんせいにしつもんしたいことがあります
荷物が届いたら受け取っておいて|にもつがとどいたらうけとっておいて
このケーキは甘くておいしいね|このけーきはあまくておいしいね
授業のノートを見せてほしい|じゅぎょうののーとをみせてほしい
今夜は早めに寝ようと思う|こんやははやめにねようとおもう
財布をどこに置いたか覚えてない|さいふをどこにおいたかおぼえてない
音楽を聞きながら勉強している|おんがくをききながらべんきょうしている
犬の散歩に行ってきます|いぬのさんぽにいってきます
ゲームばかりしていて怒られた|げーむばかりしていておこられた
久しぶりに会えてうれしかった|ひさしぶりにあえてうれしかった
道が混んでいてまだ着かない|みちがこんでいてまだつかない
冷蔵庫に何も入っていなかった|れいぞうこになにもはいっていなかった
参加できる人は返事をください|さんかできるひとはへんじをください
パソコンが急に動かなくなった|ぱそこんがきゅうにうごかなくなった
明日は朝から晴れるみたいだよ|あしたはあさからはれるみたいだよ
お風呂を沸かしておいたよ|おふろをわかしておいたよ
切符をなくして困っています|きっぷをなくしてこまっています
隣の部屋がうるさくて眠れない|となりのへやがうるさくてねむれない
次のバスは何分後に来ますか|つぎのばすはなんぷんごにきますか
鍵をかけたか心配になってきた|かぎをかけたかしんぱいになってきた"""
W = NAZORI / "webapp"; J = lambda f: json.loads((W / f).read_text(encoding="utf-8"))
test = [json.loads(l) for l in b2.TEST.read_text(encoding="utf-8").splitlines()]; usable = {s["line"] for s in test[:-b2.N_TUNE]}
used = {s["surface"] for f, ks in (("sentences.json", ("practice", "trials")), ("sentences_eval2.json", ("trials",)), ("sentences_pool.json", ("pool",))) for k in ks for s in J(f)[k]}
train = {json.loads(l)["surface"] for l in (NAZORI / "llm/data/sentences_train.jsonl").open(encoding="utf-8")}
C = sorted((s for s in bs.candidates() if s["line"] in usable and s["surface"] not in used and s["surface"] not in b2.EXCLUDE), key=lambda s: s["line"])
rng = np.random.default_rng(20261216); out = []
for L in ([s for s in C if s["pair_words"]], [s for s in C if not s["pair_words"]]):
    P = [L[i] for i in rng.permutation(len(L))]
    out += [{"set": "cor", "surface": s["surface"], "reading": "".join(c["reading"] for c in s["chunks"]), "line": s["line"]} for s in [s for s in P if s["line"] not in SKIP][:25]]
out += [{"set": "day", "surface": a, "reading": b} for a, b in (l.split("|") for l in DAY.splitlines())]
out = [out[i] for i in np.random.default_rng(1).permutation(len(out))]
for k, s in enumerate(out): s["id"] = 3000 + k
assert len(out) == 100 and len({s["surface"] for s in out}) == 100
assert not [s for s in out if s["surface"] in train | used], "学習か、前の収集と同じ文がある"
for s in out: assert 12 <= len(s["reading"]) <= 24 and kana_to_romaji(s["reading"], "hepburn"), s
(HERE / "new_sentences.json").write_text(json.dumps({"trials": out}, ensure_ascii=False, indent=1), encoding="utf-8")
for n in ("cor", "day"): g = [len(s["reading"]) for s in out if s["set"] == n]; print(n, len(g), "かなの平均", np.mean(g))
print("20 文ごとの day の数", [sum(s["set"] == "day" for s in out[i:i + 20]) for i in range(0, 100, 20)])
