"""学習の文の読みの間違いを直した版を作る（2026-12-15）。

これまでの読み（corpus.py → rq1/build_vocab.reading_of）は、単語を 1 つずつ、前後を見ずに辞書で読んでいたので、決まった型の間違いがあった：
  お父さん→おちちさん、言う→ゆう、日曜日→にちようひ、外国人→がいこくにん、一杯→いちばい、何度→なにど、六時→ろくとき、十分→じゅうふん など。
見つけ方：全部の文で、辞書（UniDic）の別の読みを候補に出し、zenz（かな漢字変換の言語モデル）で「読みとしての自然さ」が上がる組を集め
（42,564 の型 → 上位の約 1,700 組）、それを目で見て、正しいものだけを下の規則と表にした。zenz の 1 位がおかしいもの（四時→ようじ、雨→う など）は、
正しい読みを手で入れるか、捨てた。どちらでもよい読み（明日 あす／あした、日本 にほん／にっぽん など）は変えない。

正しさの見積もり（どれも学習の文から無作為に選び、読んで数えた）：直す前は 100 文に 7〜8 文に間違い。直したあとは、規則を足しながら 200 文で 5、250 文で 6、
最後に 300 文で 6（2.0%、95% の範囲 0.7〜4.3%）。最後の 6 つも規則に足した。残りは、珍しい語と、前後で読みが変わる語（市場 しじょう／いちば など）。

元のファイルは変えない。出力は data/sentences_train_<tag>.jsonl と data/words_<tag>.jsonl、変えた組の一覧 data/fix_readings_<tag>.md。
評価の文（sentences_test.jsonl）は、これまでの結果と比べるために直さない（直すと変わる文の番号だけを一覧に書く）。
学習では train_llm.py --corpus <tag>（onestroke.load_corpus）で使う。

  python fix_readings.py --tag r2            # 作る（あれば止まる）
  python fix_readings.py --tag r2 --dry      # 数だけ見る
"""

from __future__ import annotations

import argparse
import collections
import json
import random
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "common"))
from kana_romaji import kana_to_romaji  # noqa: E402

DATA = HERE / "data"
KANA = "ぁ-ゖー"
KANJI = "一-龯々〆ヵヶ"

# 語の表：表記 → (間違った読み, 正しい読み)。表記の前後に漢字・カタカナが続く語（別の語の一部）には当てない（WORD_ANY を除く）
WORDS = """
お父さん おちちさん おとうさん|地図上 ちずうえ ちずじょう|露 ろ つゆ|真っ昼間 まっひるま まっぴるま|小さき しょうさき ちいさき|難くせ がたくせ なんくせ|一蹴 いちけり いっしゅう|御社 ごしゃ おんしゃ|一家族 いちかぞく ひとかぞく|三分の理 さんふんのり さんぶんのり|お母さん おははさん おかあさん|お兄さん おあにさん おにいさん|お姉さん おあねさん おねえさん|父さん ちちさん とうさん|母さん ははさん かあさん|兄さん あにさん にいさん|姉さん あねさん ねえさん|お父さま おちちさま おとうさま|お父様 おちちさま おとうさま|お母さま おははさま おかあさま|お母様 おははさま おかあさま|母様 ははさま かあさま|お父ちゃん おちちちゃん おとうちゃん|御父さん おちちさん おとうさん|御母さん おははさん おかあさん|お祖父さん おそふさん おじいさん|お祖母さん おそぼさん おばあさん|お爺さん おじじさん おじいさん|祖父さん そふさん じいさん|祖母さん そぼさん ばあさん
世界中 せかいちゅう せかいじゅう|一日中 いちにちちゅう いちにちじゅう|一年中 いちねんちゅう いちねんじゅう|一晩中 いちばんちゅう ひとばんじゅう|日本中 にほんちゅう にほんじゅう|国中 こくちゅう くにじゅう|家中 かちゅう いえじゅう|体中 たいちゅう からだじゅう|身体中 しんたいちゅう からだじゅう|今日中 こんにちちゅう きょうじゅう|一両日中 いちりょうにっちゅう いちりょうじつちゅう
一晩 いちばん ひとばん|丸一晩 まるいちばん まるひとばん|一昨日 いっさくにち おととい|一粒 いちつぶ ひとつぶ|一束 いちたば ひとたば|一組 いちくみ ひとくみ|一箱 いちばこ ひとはこ|一瓶 いちびん ひとびん|一切れ いちきれ ひときれ|一時 いちとき いちじ|一芝居 いちしばい ひとしばい|一財産 いちざいさん ひとざいさん|一風呂 いちふろ ひとふろ|一寝入り いちねいり ひとねいり|一頑張り いちがんばり ひとがんばり|一回り小さい いちまわりちいさい ひとまわりちいさい|二重 にじゅう にじゅう|半日 はんじつ はんにち|数日間 すうかかん すうじつかん|二日 ふたか ふつか|二日間 ふたかかん ふつかかん|二日酔い ふたかよい ふつかよい|二三日 にみっか にさんにち|四日 よんにち よっか|七日 ななにち なのか|二十歳 にじゅうさい はたち|四月 よんがつ しがつ|七月 なながつ しちがつ|九月 きゅうがつ くがつ|四人 よんにん よにん|四年生 よんねんせい よねんせい|二羽 にはね にわ|三本 みもと さんぼん|二枚 にばい にまい|一枚 いちばい いちまい|五人 ごひと ごにん|七面鳥 ななめんとり しちめんちょう|十中八九 じゅうちゅうはちきゅう じっちゅうはっく|四六時中 よんろくときちゅう しろくじちゅう|三叉路 さんさじ さんさろ|二言三言 にごんさんげん ふたことみこと|七五三 ななごさん しちごさん|八方手 はっぽうしゅ はっぽうて|三つ子 みっつこ みつご|九柱戯 きゅうじぎ きゅうちゅうぎ
実を言う じつをゆう じつをいう|何時の間に なにときのあいだに いつのまに|何時の間に なにときのまに いつのまに|何時の間にか なにときのまにか いつのまにか
世間話 せけんはなし せけんばなし|背の高 せのこう せのたか|背の高さ せのこうさ せのたかさ|背が低 せがてい せがひく|富士山 ふじやま ふじさん|阿蘇山 あそやま あそさん|無作法 むさほう ぶさほう|不作法 ふさほう ぶさほう|無沙汰 むさた ぶさた|無遠慮 むえんりょ ぶえんりょ|無気味 むきみ ぶきみ|不気味 ふきみ ぶきみ|無器量 むきりょう ぶきりょう|不器用 ふきよう ぶきよう|無器用 むきよう ぶきよう|不格好 ふかっこう ぶかっこう|不愛想 ふあいそ ぶあいそ|不調法 ふちょうほう ぶちょうほう|無理強い むりつよい むりじい
臆病者 おくびょうしゃ おくびょうもの|馬鹿者 ばかしゃ ばかもの|未熟者 みじゅくしゃ みじゅくもの|人気者 にんきしゃ にんきもの|厄介者 やっかいしゃ やっかいもの|裏切り者 うらぎりしゃ うらぎりもの|調子者 ちょうししゃ ちょうしもの|奴等 やつとう やつら
腕時計 うでとけい うでどけい|目覚まし時計 めざましとけい めざましどけい|目覚し時計 めざましとけい めざましどけい|置き時計 おきとけい おきどけい|金時計 きんとけい きんどけい|古時計 ことけい ふるどけい|水不足 みずふそく みずぶそく|睡眠不足 すいみんふそく すいみんぶそく|寝不足 ねふそく ねぶそく|運動不足 うんどうふそく うんどうぶそく|食糧不足 しょくりょうふそく しょくりょうぶそく|力不足 ちからふそく ちからぶそく|手不足 てふそく てぶそく|経験不足 けいけんふそく けいけんぶそく|犬小屋 いぬこや いぬごや|山小屋 やまこや やまごや|馬小屋 うまこや うまごや|水車小屋 すいしゃこや すいしゃごや|座布団 ざふとん ざぶとん|角砂糖 かくさとう かくざとう|和菓子 わかし わがし|太鼓判 たいこはん たいこばん|影法師 かげほうし かげぼうし|文庫本 ぶんこほん ぶんこぼん|食器棚 しょっきたな しょっきだな|ビニール袋 びにーるふくろ びにーるぶくろ|谷底 たにそこ たにぞこ|雪景色 ゆきけしき ゆきげしき|雪化粧 ゆきけしょう ゆきげしょう|厚化粧 あつけしょう あつげしょう|雪合戦 ゆきかっせん ゆきがっせん|露天風呂 ろてんふろ ろてんぶろ|大風呂敷 おおふろしき おおぶろしき|改札口 かいさつこう かいさつぐち|非常口 ひじょうくち ひじょうぐち|電話口 でんわこう でんわぐち|出入り口 でいりくち でいりぐち|夫婦喧嘩 ふうふけんか ふうふげんか|口喧嘩 くちけんか くちげんか|金切り声 かなきりこえ かなきりごえ|猫なで声 ねこなでこえ ねこなでごえ|泥試合 どろしあい どろじあい|練習試合 れんしゅうしあい れんしゅうじあい|小部屋 こへや こべや|相部屋 あいへや あいべや|身支度 みしたく みじたく|気苦労 きくろう きぐろう|鉄砲玉 てっぽうたま てっぽうだま|手拍子 てひょうし てびょうし|トントン拍子 とんとんひょうし とんとんびょうし|男癖 おとこくせ おとこぐせ|浮き足立 うきあした うきあしだ|相手方 あいてかた あいてがた|先生方 せんせいほう せんせいがた|アマゾン川 あまぞんかわ あまぞんがわ|最上川 さいじょうかわ もがみがわ|シャボン玉 しゃぼんたま しゃぼんだま|城下町 じょうかちょう じょうかまち|骨折り損 ほねおりそん ほねおりぞん|自慢話 じまんはなし じまんばなし|物知り顔 ものしりかお ものしりがお|小魚 こさかな こざかな
日曜日 にちようひ にちようび|月曜日 げつようひ げつようび|火曜日 かようひ かようび|水曜日 すいようひ すいようび|木曜日 もくようひ もくようび|金曜日 きんようひ きんようび|土曜日 どようひ どようび|何曜日 なんようひ なんようび|誕生日 たんじょうひ たんじょうび|記念日 きねんひ きねんび|予定日 よていひ よていび|給料日 きゅうりょうにち きゅうりょうび|締め切り日 しめきりひ しめきりび|生年月日 せいねんがつにち せいねんがっぴ|製造年月日 せいぞうねんがつにち せいぞうねんがっぴ|年月日 ねんがつにち ねんがっぴ
速さ そくさ はやさ|暑 しょ あつ|寒 かん さむ|泳 えい およ|貧 ひん まず|深 しん ふか|賢 けん かしこ|暗 あん くら|弱 じゃく よわ|低 てい ひく|善 ぜん よ|良 りょう よ|多 さわ おお|歩 ふ ある|泣 なき な|放 ほう はな|失 な うしな|失 ね うしな|緩 ゆり ゆる|免 まぬが まぬが|醜 みにき みにく|分厚 ぶあち ぶあつ|憎 ぞう にく|心憎 こころにき こころにく|驚 おどろき おどろ|継 つぎ つ|受 じゅ う|割 わり わ|囲 めぐ かこ|快 い こころよ|剃 そ そ|昇り降 のぼりお のぼりお|嘲笑 あざけわら あざわら|軽々 けいけい かるがる|休 きゅう やす|易 やし やす|厚 あつし あつ|広 ひろし ひろ|直 ちょく なお
丸 まり まる|史 ふみ し|蝙蝠 かわほり こうもり|小麦粉 こむぎこな こむぎこ|洗濯物 せんたくぶつ せんたくもの|農作物 のうさくぶつ のうさくぶつ|道案内 どうあんない みちあんない|意地悪 いじあく いじわる|私生活 わたしせいかつ しせいかつ|私的 わたしてき してき|間一髪 まいっぱつ かんいっぱつ|水蒸気 みずじょうき すいじょうき|水道管 みずどうかん すいどうかん|氷点下 ひょうてんした ひょうてんか|水面下 すいめんした すいめんか|類人猿 るいじんさる るいじんえん|永久歯 えいきゅうは えいきゅうし|大文字 だいもじ おおもじ|赤十字 あかじゅうじ せきじゅうじ|昼飯 ちゅうはん ひるめし|朝食後 あさしょくご ちょうしょくご|歯痛 しつう しつう|発明家 はつめいや はつめいか|劇作家 げきさくか げきさっか|見本市 みほんし みほんいち|応接間 おうせつかん おうせつま|世間体 せけんたい せけんてい|相反 あいはん あいはん|強情 ごうじょ ごうじょう|獰猛 ねいもう どうもう|世知辛 せちつら せちがら|油絵具 あぶらえぐ あぶらえのぐ|木工芸 きこうげい もっこうげい|生化学 なまかがく せいかがく|緑内障 みどりないしょう りょくないしょう|白内障 しろないしょう はくないしょう|水疱瘡 すいほうそう みずぼうそう|初対面 はつたいめん しょたいめん|物価高 ぶっかこう ぶっかだか|最高峰 さいこうぽう さいこうほう|床板 ゆかいた ゆかいた|表沙汰 ひょうさた おもてざた|先見の明 せんけんのあきら せんけんのめい|水を得た魚 みずをえたさかな みずをえたうお|猫の額 ねこのがく ねこのひたい|後生大事 こうせいだいじ ごしょうだいじ|高山植物 たかやましょくぶつ こうざんしょくぶつ|荷が重 にがじゅう にがおも|腹を空 なかをあ はらをす|年が上 ねんがじょう としがうえ|意気地 いきち いくじ|過去形 かこかたち かこけい|胡坐 こざ あぐら|座右 ざう ざゆう|異国情緒 いこくじょうちょ いこくじょうちょ|言語道断 げんごどうだん ごんごどうだん|地ビール ちびーる じびーる|徳川家 とくがわか とくがわけ|大掃除 だいそうじ おおそうじ|小道具 しょうどうぐ こどうぐ|散歩道 さんぽどう さんぽみち|帳面 ちょうづら ちょうめん|歩兵 ふひょう ほへい|女店員 じょてんいん おんなてんいん|女主人公 じょしゅじんこう おんなしゅじんこう|言葉の綾 ことばのりょう ことばのあや|枯木 こぼく かれき|宇宙人 うちゅうにん うちゅうじん|火事場 かじじょう かじば|避難場所 ひなんじょうしょ ひなんばしょ|一軒家 いちけんや いっけんや|荷馬車 にうましゃ にばしゃ|姫君 ひめくん ひめぎみ|小奇麗 しょうきれい こぎれい|占星学 せんせいがく せんせいがく|真に受 しんにう まにう|床に就 ゆかにつ とこにつ|床に就 ゆかにづ とこにつ|年子 としご としご|上手 かみて じょうず|聞き上手 ききかみて ききじょうず|正気 せいき しょうき|運動場 うんどうじょう うんどうじょう|目に留 めにとど めにと|書き留 かきとど かきと|目覚め めざめ めざめ|大勢 おおぜい おおぜい|乳 ちち ちち|角笛 かくぶえ つのぶえ|大木 たいぼく たいぼく|川沿い かわそい かわぞい|粉薬 こぐすり こなぐすり|証明済み しょうめいずみ しょうめいずみ|大喧嘩 だいけんか おおげんか|大怪我 だいけが おおけが|大酒 おおざけ おおざけ
"""
# 続く漢字があっても当てる（語の一部でも読みが決まっている）
WORD_ANY = {"暑", "寒", "泳", "貧", "深", "賢", "暗", "弱", "低", "善", "良", "多", "歩", "泣", "放", "失", "緩", "醜", "憎", "驚", "継", "受", "割", "囲", "快", "休", "易", "厚", "広", "直"}
# 上の 1 文字の語は、すぐ後ろが送りがな（ひらがな）のときだけ当てる。これらの読みが正しい別の場合を避けるための、次の文字の条件
NEXT = {"暑": "いくさかけがす", "寒": "いくさかけがす", "泳": "いぎぐげごが", "貧": "し", "深": "いくさかけめまみ", "賢": "いくさかけ", "暗": "いくさかけがす", "弱": "いくさかけまめっ",
        "低": "いくさかけ", "善": "いくさかけ", "良": "いくさかけ", "多": "いくさかけ", "歩": "いかきくけこ", "泣": "いかきくけこ", "放": "しさすせ", "失": "わいうえっ", "緩": "いくさかめむん",
        "醜": "いくさかけ", "憎": "いくさかけむまみめん", "驚": "いかきくけこ", "継": "いがぎぐげご", "受": "けか", "割": "らりるれろっ", "囲": "まみむめも", 
        "快": "いくさかけ", "休": "まみむめもん", "易": "しい", "厚": "いくさかけ", "広": "いくさかけがま", "直": "さしすせそ"}
PERSON = ("日本 外国 英国 米国 中国 西洋 東洋 宇宙 地球 有名 文化 一般 現代 現地 原始 野蛮 日系 アメリカ イギリス フランス ドイツ イタリア ロシア スペイン カナダ ギリシャ ヨーロッパ オーストラリア メキシコ エジプト "
          "アイルランド トルコ デーン パリサイ セルビア インド スイス オランダ ローマ ユダヤ アラブ ベトナム タイ ブラジル キューバ ポーランド ハンガリー スウェーデン ノルウェー デンマーク ベルギー アフリカ アジア "
          "イラク イラン トロイ ケルト ラテン 韓国 朝鮮 蒙古 異邦 知識 国際 社会 芸能 個 成 老 欧米 東京 大阪 京都 東北 関西").split()
HON = ("行儀 茶 礼 付き合い 世辞 粗末 支払い 医者 歳暮 中元 湯 泊まり 待ち 待た 知らせ 伝え 察し 出で 与え 立ち寄り 返事").split()            # 御＋語 → お
DIGIT = "一二三四五六七八九十百千"
SMALL_TSU = {"か": "いっ", "さ": "いっ", "し": "いっ", "す": "いっ", "せ": "いっ", "そ": "いっ", "た": "いっ", "ち": "いっ", "つ": "いっ", "と": "いっ", "き": "いっ", "く": "いっ", "け": "いっ", "こ": "いっ",
             "は": "いっ", "ひ": "いっ", "ふ": "いっ", "へ": "いっ", "ほ": "いっ", "ぽ": "いっ", "ば": "いっ", "ぴ": "いっ", "ぷ": "いっ", "ぺ": "いっ"}
HALF = str.maketrans("はひふへほばびぶべぼ", "ぱぴぷぺぽぱぴぷぺぽ")
# 一＋数える言葉で、促音になるもの（いち→いっ。は行は、ぱ行に）
ICHI = ("週間 歩 等賞 等 周 回 回戦 冊 個 匹 杯 曲 軒 銭 泊 発 点 滴 片 隻 件 首 階 頭 足 兎 ヶ月 か月 カ月 ヵ月 生涯 通 戸 品 歳 才 致 体 隊 節 説 層 緒 斉 般 斗 票 筆 遍 夫多妻").split()


def load(path: Path) -> list[dict]:
    return [json.loads(s) for s in path.read_text(encoding="utf-8").splitlines() if s]


def table() -> list[tuple[str, str, str]]:
    out = []
    for line in WORDS.strip().splitlines():
        for item in line.split("|"):
            s, o, n = item.split(" ")
            if o != n:
                out.append((s, o, n))
    return sorted(out, key=lambda x: -len(x[0]))


TABLE = table()
TAIL = re.compile(f"[{KANA}]*")


def kata2hira(s: str) -> str:
    return "".join(chr(ord(c) - 0x60) if "ァ" <= c <= "ヶ" else c for c in s)


def replace_at(surface: str, reading: str, s: str, old: str, new: str, free: bool) -> str | None:
    """surface の中の s の読み old を new にした読み。前後のひらがなが読みの中でも同じ並びで続いていることを確かめる。合わなければ None。"""
    i = surface.find(s)
    while i >= 0:
        pre, post = surface[:i], surface[i + len(s):]
        ok = free or not ((pre and re.match(f"[{KANJI}ァ-ヶー]", pre[-1]) and re.match(f"[{KANJI}]", s[0]))
                          or (post and re.match(f"[{KANJI}]", post[0]) and re.match(f"[{KANJI}]", s[-1])))
        if ok:
            tail = kata2hira(TAIL.match(kata2hira(post)).group(0)) if not re.match(f"[{KANJI}]", post[:1] or "x") else ""
            head = kata2hira(re.search(f"[{KANA}ァ-ヶ]*$", pre).group(0))
            for j in range(len(reading) - len(old) + 1):
                if reading.startswith(old, j) and reading[:j].endswith(head) and reading[j + len(old):].startswith(tail):
                    if (not pre or j > 0) and (pre or j == 0) and (post or j + len(old) == len(reading)):
                        return reading[:j] + new + reading[j + len(old):]
        i = surface.find(s, i + 1)
    return None


def fix_chunk(surface: str, reading: str, prev: str, sent: str) -> tuple[str, list[str]]:
    """1 文節の読みを直す。返り値は (新しい読み, 当てた規則の名前)。prev は前までの文節の表記、sent は文全体の表記。"""
    why = []

    def sub(name, s, old, new, free=False):
        nonlocal reading
        r = replace_at(surface, reading, s, old, new, free)
        if r is not None and r != reading:
            reading = r
            why.append(f"{name}：{s} {old}→{new}")

    # 1) 語の表（長い語から）
    for s, o, n in TABLE:
        if s in surface and o in reading:
            if len(s) == 1 and s in NEXT:
                k = surface.find(s)
                if surface[k + 1: k + 2] not in NEXT[s] or not surface[k + 1: k + 2]:
                    continue
                if k > 0 and re.match(f"[{KANJI}]", surface[k - 1]):          # 見失う・水泳・追放 など、前に漢字が付く語には当てない
                    continue
            sub("語", s, o, n, free=s in WORD_ANY)
    if re.match("抱[いかきくけこ]", surface) and reading.startswith("いだ") and re.search("赤ん坊|赤ちゃん|子供|子ども|息子|娘|人形|腕|胸|肩|妻|猫|犬|抱き", sent):
        reading, why = "だ" + reading[2:], why + ["抱く（人・物を腕に）：いだ→だ"]                    # 考え・希望を抱く は「いだく」のまま
    if "被" in surface and "かぶ" in reading and re.search("損害|被害|迷惑|損失|罰|恩|害を", sent):
        sub("被る（害を受ける）", "被", "かぶ", "こうむ", free=True)                                       # 帽子を被る は「かぶる」のまま
    # 2) 言う（ゆ→い）。「ゆ」が正しい言葉（ゆう＝夕・結う など）は表記で区別できる
    for m in re.finditer("言(?=[うわいえおっ])", surface):
        sub("言う", "言", "ゆ", "い", free=True)
        break
    # 3) 〜人（国・地域など。にん→じん）
    for p in PERSON:
        if p + "人" in surface:
            h = {"日本": "にほん", "外国": "がいこく", "英国": "えいこく", "米国": "べいこく", "中国": "ちゅうごく"}.get(p)
            r = re.sub((re.escape(h) if h else "(?<=.)") + "にん(?!き|ぎょう|げん|しき|ずう|ず|たい|む|そう)", lambda mm: (h or "") + "じん", reading, count=1)
            if r != reading and surface.count("人") == 1:
                reading = r
                why.append(f"〜人：{p}人 にん→じん")
            break
    # 4) 達（とおる→たち）、人達
    if "達" in surface and "とおる" in reading:
        reading = reading.replace("とおる", "たち", 1)
        why.append("達：とおる→たち")
    # 5) 何＋数える言葉
    for s, o, n in (("何時間", "なにじかん", "なんじかん"), ("何時", "なにとき", "なんじ"), ("何人", "なににん", "なんにん"), ("何人", "なにじん", "なんにん"), ("何年", "なにねん", "なんねん"),
                    ("何度", "なにど", "なんど"), ("何回", "なにかい", "なんかい"), ("何番", "なにばん", "なんばん"), ("何日", "なににち", "なんにち"), ("何ヶ月", "なにかげつ", "なんかげつ"),
                    ("何か月", "なにかげつ", "なんかげつ"), ("何分", "なにふん", "なんぷん"), ("何名", "なにめい", "なんめい"), ("何歳", "なにさい", "なんさい"), ("何歳", "なにとし", "なんさい"),
                    ("何週間", "なにしゅうかん", "なんしゅうかん"), ("何枚", "なにまい", "なんまい"), ("何本", "なにほん", "なんぼん"), ("何冊", "なにさつ", "なんさつ"), ("何階", "なにかい", "なんがい"),
                    ("何月", "なにつき", "なんがつ"), ("何月", "なにがつ", "なんがつ"), ("何十", "なにじゅう", "なんじゅう"), ("何百", "なにひゃく", "なんびゃく"), ("何千", "なにせん", "なんぜん"),
                    ("何とか", "なにとか", "なんとか"), ("何らか", "なにらか", "なんらか"), ("何とも", "なにとも", "なんとも"), ("何としても", "なにとしても", "なんとしても")):
        if s in surface and o in reading:
            sub("何〜", s, o, n, free=True)
    if re.match("何(で|の|だ|と(?!か|も|し)|なら)", surface) and reading.startswith("なに"):      # 何で・何の・何だ・何と・何です → なん
        reading = "なん" + reading[2:]
        why.append("何＋で・の・だ・と：なに→なん")
    # 6) 数＋時（とき→じ）、数＋歳（とし→さい）、分、人
    m = re.search(f"([{DIGIT}]+)時", surface)
    if m and "とき" in reading and not re.search("時(代|折|々)", surface):
        k = reading.index("とき")
        num = {"よん": "よ", "きゅう": "く", "なな": "しち"}
        head = reading[:k]
        for a, b in num.items():
            if head.endswith(a):
                head = head[: -len(a)] + b
        reading = head + "じ" + reading[k + 2:]
        why.append("数＋時：とき→じ")
    if re.search(f"[{DIGIT}]歳", surface) and "とし" in reading:
        reading = reading.replace("とし", "さい", 1)
        why.append("数＋歳：とし→さい")
    if re.search(f"(?<![{DIGIT}数])十分", surface) and "じゅうふん" in reading:
        after = surface[surface.index("十分") + 2:] + sent[len(prev) + len(surface):]
        t = re.match("(間(?!に合)|後|前|ほど|くらい|ぐらい|ごと|おき|以内|遅|早|歩|待|休|過|で(行|着|終|歩)|も(すれば|待|歩|か)|か(か|ら))", after)
        reading = reading.replace("じゅうふん", "じゅっぷん" if t else "じゅうぶん", 1)
        why.append("十分：じゅうふん→" + ("じゅっぷん" if t else "じゅうぶん"))
    if re.search(f"[{DIGIT}]分の[{DIGIT}]", surface + sent[len(prev) + len(surface):][:1]) and "ふんの" in reading:
        reading, why = reading.replace("ふんの", "ぶんの", 1), why + ["〜分の〜：ふん→ぶん"]
    for s, o, n in (("十分", "じゅうふん", "じゅっぷん"), ("一分", "いちふん", "いっぷん"), ("三分", "さんふん", "さんぷん"), ("四分", "よんふん", "よんぷん"), ("六分", "ろくふん", "ろっぷん"), ("八分", "はちふん", "はっぷん")):
        if s in surface and o in reading:
            sub("数＋分", s, o, n, free=True)
    if "一本" in surface:
        sub("一本", "一本", "いちぽん", "いっぽん", free=True)
        sub("一本", "一本", "いちほん", "いっぽん", free=True)
    if re.search("[二三四五六七八九]十本", surface):
        sub("十本", "十本", "じゅうぽん", "じゅっぽん", free=True)
    # 7) 一＋数える言葉（いち→いっ）
    for w in ICHI:
        k = surface.find("一" + w)
        if k >= 0 and (k == 0 or surface[k - 1] not in DIGIT + "第唯統同均万") and not (w in ("通", "体", "隊", "品", "家族", "戸", "般", "節", "層") and w == "通" and "いちどおり" in reading):
            j = reading.find("いち")
            while j >= 0 and j + 2 < len(reading) and reading[j + 2] in SMALL_TSU:                      # 一歩一歩 は 2 回
                nxt = reading[j + 2]
                reading = reading[:j] + "いっ" + (nxt.translate(HALF) if nxt in "はひふへほばびぶべぼ" else nxt) + reading[j + 3:]
                why.append(f"一＋{w}：いち→いっ")
                j = reading.find("いち") if surface.count("一" + w) > 1 else -1
            break
    # 8) 御〜
    for w in HON:
        if surface.startswith("御" + w) and reading.startswith("ご"):
            reading = "お" + reading[1:]
            why.append(f"御{w}：ご→お")
            break
    # 9) 間（〜する間。ま→あいだ）。「いつの間に」「あっという間に」「間に合う」「間もなく」などは「ま」のまま
    if surface.startswith("間") and reading.startswith("ま"):
        rest = surface[1:]
        keep = re.match("(も(な|無)|に合|違|近|際|抜|口|取り|柄|隔|引|合い|髪|延|男|奥|仕切|が(悪|持|抜)|を置|借|食|食らっ|切り|宮|尺|章)", rest) or rest.startswith("に") and re.match(".*(合|あ[いうえっわ])", rest + sent[len(prev) + len(surface):][:2])
        if not keep and not re.search("(いつの|という|つかの|束の|瞬く|またたく|知らぬ|知らない)$", prev):
            reading = "あいだ" + reading[1:]
            why.append("間：ま→あいだ")
    # 9b) 検査で読んだ 200 文から足した規則（2026-12-15）
    nxt = sent[len(prev) + len(surface):]
    if surface.endswith("小さ") and reading.endswith("ちいささ"):                     # 小さすぎる・小さくない など
        reading, why = reading[:-1], why + ["小さ：ちいささ→ちいさ"]
    if re.match("行[っわ]", surface) and reading.startswith("いっ") and re.search("を$", prev) and not re.search("(道|先|通り|山道|街|町|橋|海|空|川|上|下|中|前|後|横|間|先端|ホーム|廊下)を$", prev) and not surface.startswith("行ったり"):
        reading, why = "おこなっ" + reading[2:], why + ["〜を行った：いっ→おこなっ"]
    if re.match(f"中(?![{KANJI}])", surface) and reading.startswith("なか") and prev and re.match(f"[{KANJI}ァ-ヶ]", prev[-1]) and not re.search("(夜|真|背|腹|田|竹|山|野|水|町|連|世|胎|御|畑|暮れ|最)$", prev):
        j = "じゅう" if re.search("(部屋|村|街|島|世界|学校|市|家|国|体|全身|顔|店|会社|アメリカ|ヨーロッパ|東京|地球|年|一晩|一日|冬|夏|春|秋)$", prev) else "ちゅう"
        reading, why = j + reading[2:], why + [f"〜中：なか→{j}"]
    if re.match(f"箱(?![{KANJI}])", surface) and reading.startswith("ばこ"):
        reading, why = "は" + reading[1:], why + ["箱：ばこ→はこ"]
    for a, b, c_ in (("二人", "ふたり", "ににん"), ("一人", "ひとり", "いちにん")):
        if re.search(f"[十百千]{a}", surface) and b in reading:                        # 十二人・百一人 など
            reading, why = reading.replace(b, c_, 1), why + [f"十{a}：{b}→{c_}"]
    if re.match(f"年(?![{KANJI}])", surface) and reading.startswith("ねん") and not re.match("年(間|度|代|ぶり|おき|ごと|以上|以内|後|前|生|中|に(一|二|三|四|五|何|数|1|2|3)[度回])", surface) and not re.search(f"[{DIGIT}何数半毎〇０-９0-9幾翌前同隔周]$", prev):
        reading, why = "とし" + reading[2:], why + ["年（数字のあとでない）：ねん→とし"]
    if surface.startswith("方") and reading.startswith("ほう") and re.search(f"[{KANJI}][しきりみびぎちけめれせえべげてね]$", prev) and not re.search("(その|この|あの|どの)$", prev):
        reading, why = "かた" + reading[2:], why + ["〜し方（やり方）：ほう→かた"]
    if surface.startswith("町中が") and reading.startswith("まちなか"):
        reading, why = "まちじゅう" + reading[4:], why + ["町中が：まちなか→まちじゅう"]
    if surface == "大" and reading == "おお" and re.match("嫌|好|喜|満足|成功|混乱|賛成|反対|歓迎|至急|丈夫|部分|事件|問題|都市|統領|企業|流行|失敗|騒ぎ|作家|家族|自然|学|事", nxt) and not nxt.startswith("騒ぎ"):
        reading, why = "だい", why + ["大：おお→だい"]
    # 10) 金（きん→かね）。金属・色の金は「きん」のまま
    if re.match("金(?![" + KANJI + "ァ-ヶ])", surface) and reading.startswith("きん") and not re.search("銀|鉄|銅|鉱|純|属|輝|掘|重い|宝石|ダイヤ|指輪|メダル|ゴールド|延べ|プラチナ|輪|色|沈黙|雄弁|張り|砂|時計|冠|像|鎖|卵|がちょう|ガチョウ|ネックレス|ボタン|髪|メッキ", sent):
        reading = "かね" + reading[2:]
        why.append("金：きん→かね")
    return reading, why


def fix_sentence(s: dict, word: bool = False) -> tuple[dict, list]:
    """1 文を直す。word=True（単語だけの入力）では、前後の文で決まる規則（金・間・十分・数＋時）を使わない。"""
    prev, sent, chunks, log = "", "".join(c["surface"] for c in s["chunks"]), [], []
    for c in s["chunks"]:
        r, why = fix_chunk(c["surface"], c["reading"], prev, sent)
        if word and any(w.split("：")[0] in ("金", "間", "十分", "数＋時") for w in why):
            r, why = c["reading"], []
        if why and r != c["reading"]:
            try:
                d = dict(c, reading=r, hepburn=kana_to_romaji(r), kunrei=kana_to_romaji(r, "kunrei"))
            except ValueError:
                d = c
            if d is not c:
                log.append((c["surface"], c["reading"], r, why))
            c = d
        chunks.append(c)
        prev += c["surface"]
    return (dict(s, chunks=chunks) if log else s), log


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", default="r2")
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--show", type=int, default=0, help="直した例を、規則ごとに N 個まで表示する")
    args = ap.parse_args()
    outs = {k: DATA / f"{k}_{args.tag}.jsonl" for k in ("sentences_train", "words")}
    if not args.dry and any(p.exists() for p in outs.values()):
        raise SystemExit(f"すでにある: {', '.join(p.name for p in outs.values() if p.exists())}（--tag を変える）")
    rules, pairs, ex, n_sent = collections.Counter(), collections.Counter(), collections.defaultdict(list), {}
    res = {}
    for k in ("sentences_train", "words", "sentences_test"):
        src = load(DATA / f"{k}.jsonl")
        new, hit = [], []
        for i, s in enumerate(src):
            t, log = fix_sentence(s, word=k == "words")
            new.append(t)
            if log:
                hit.append(i)
                for surf, o, n, why in log:
                    pairs[(surf, o, n)] += 1
                    for w in why:
                        rules[w] += 1
                        ex[w].append(("".join(c["surface"] for c in s["chunks"]), surf, o, n))
        res[k], n_sent[k] = new, (len(hit), len(src), hit)
    if args.show:
        print("単語で直したもの：" + "、".join(f"{a['surface']}（{a['chunks'][0]['reading']}→{b['chunks'][0]['reading']}）" for a, b in zip(load(DATA / 'words.jsonl'), res["words"]) if a is not b and a != b))
    for k, (h, n, _) in n_sent.items():
        print(f"{k}: 直した文 {h}／{n}（{h / n:.1%}）")
    print(f"規則 {len(rules)}、直した文節 {sum(pairs.values())}、組 {len(pairs)}")
    if args.show:
        rng = random.Random(0)
        for w, c in rules.most_common():
            print(f"[{c}] {w}｜" + "｜".join(f"{a}（{o}→{n}）" for a, _, o, n in rng.sample(ex[w], min(args.show, len(ex[w])))))
    if args.dry:
        return 0
    for k, p in outs.items():
        with open(p, "w", encoding="utf-8") as f:
            for s in res[k]:
                f.write(json.dumps(s, ensure_ascii=False) + "\n")
        print("書き出し:", p)
    L = [f"# 学習の文の読みを直した一覧（{args.tag}）", "", "`fix_readings.py` が作った。元のファイルは変えていない。", ""]
    L += [f"- {k}：直した文 {h}／{n}" for k, (h, n, _) in n_sent.items()]
    L += [f"- 評価の文（sentences_test.jsonl）は直していない。直すと変わる文の番号：{', '.join(map(str, n_sent['sentences_test'][2]))}", "",
          "| 回数 | 規則 |", "|---|---|"] + [f"| {c} | {w} |" for w, c in rules.most_common()]
    L += ["", "| 回数 | 表記 | 前の読み | 直した読み |", "|---|---|---|---|"] + [f"| {c} | {a} | {o} | {n} |" for (a, o, n), c in pairs.most_common()]
    (DATA / f"fix_readings_{args.tag}.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("書き出し:", DATA / f"fix_readings_{args.tag}.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
