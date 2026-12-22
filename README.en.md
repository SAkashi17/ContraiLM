# ContraiLM · Swipe typing for Japanese on iPhone

[日本語](README.md) · **English**　|　[iOS keyboard](nazori-ios/README.md) · [Datasets](datasets/README.md) · [Evaluation](reports/なぞり入力の性能診断.md) · [Training](nazori/llm/README.md)

To type **窓を開けた** (“I opened the window”), slide your finger over the letters in `mado` → `wo` → `aketa` on a QWERTY keyboard. You can trace the whole sentence in one stroke or lift your finger between strokes. ContraiLM infers the phonetic reading **まどをあけた** from your movements and suggests how to write it using kanji and kana. Everything runs on the iPhone, offline.

![Two paths across a QWERTY keyboard: a recorded swipe on the left and a synthetic swipe on the right.](datasets/preview.png)

*Left: a recorded swipe for 窓を開けた (“I opened the window”). Right: a synthetic swipe for 息切れがします (“I’m short of breath”). The green dot marks the start of each swipe and the orange square marks the end.*

I built the model and keyboard as an independent project for a 2026 AI course. ContraiLM stands for **CON**tinuous **TRA**jectory **I**nterpretation **L**anguage **M**odel.

> **What you can run:** The public datasets and plotting example work without trained weights. The weights are not included, so you can’t build a working keyboard from this repository alone. The detailed experiment notes are in Japanese.

## From a swipe to a sentence

A finger crosses many keys on its way to the next letter. Which ones did the user mean to type? ContraiLM uses both the motion of the finger and the likelihood of the Japanese text.

1. **Encode the gesture.** A trajectory encoder estimates letter probabilities over time from finger position, direction, distance to each key and pauses.
2. **Predict readings and written forms.** A Japanese language model based on zenz-v2.5 takes the encoded gesture as input. A CTC score measures how well each proposed reading fits the swipe. When the user lifts their finger, the decoder keeps up to 16 hypotheses at each search step and generates written forms for up to four readings.
3. **Rank the candidates.** When dictionary lookup is enabled, the decoder retrieves up to 12 words that fit the gesture. It ranks candidates using language model scores, gesture alignment and dictionary adjustments.

The code calls this model `SwipeLLM`. The experiment notes call it 一体型. The cascade baseline (カスケード型) runs gesture recognition, dictionary lookup, language model scoring and kana-to-kanji conversion as separate stages.

## How often did it get the sentence right?

I replayed my own recorded swipes through the keyboard’s Swift decoder using the same model weights. The table measures whether the **entire phonetic reading** matched the reference. Choosing the right kanji is a separate task.

| Input | Exact reading at rank 1 | Exact reading in top 3 | Kana character error rate |
|---|---:|---:|---:|
| Sentences | 132 / 180 (73.3%) | 144 / 180 (80.0%) | 4.13% |
| Short inputs | 211 / 250 (84.4%) | 227 / 250 (90.8%) | 6.41% |

The top **written form**, including kanji, matched the reference exactly for 112 of the 180 sentences. Of the 48 sentences where the top reading was wrong, 36 lacked the correct reading anywhere in the candidate list. Reranking alone cannot fix those 36 cases.

These are single-user development results. Some short inputs reuse gestures or phrases from the sentence set. I used both sets throughout development, so the results do not establish accuracy on new users or unseen inputs.

## Reducing on-device latency

The dictionary only accepts readings up to 14 kana long. I changed the [keyboard decoder](nazori-ios/OnDevice/SentenceReader.swift) to skip dictionary lookup and rescoring when its leading reading is already 15 kana or longer. The [evaluation configuration (X)](nazori-ios/compare/README.md) uses the same weights and still searches the dictionary for long sentences.

- **Speed:** I replayed four synthetic sentences ten times each on an iPhone 17 Pro Max. For the three that skipped lookup, mean inference time at finger lift fell from **438.3 ms to 270.9 ms**, a **38.2% reduction**. This excludes initial model loading and screen rendering.
- **Output:** In a separate Mac replay of all 430 development inputs, the top reading and written form stayed the same in every case. The top three suggestions or their order changed in 35 cases.

[Measurements and error analysis](reports/なぞり入力の性能診断.md) · [On-device benchmark](nazori-ios/App/Bench.swift) · [Comparison with the iOS keyboard](nazori-ios/compare/README.md)

## Try the data

The [datasets](datasets/README.md) contain **1,496 input records** from one iPhone user and **10,000 synthetic Japanese sentences** (26,611 strokes). I generated the latter by stitching together segments of English swipes in Japanese romanization order.

Run these commands from the repository root. The [example](datasets/load_example.py) reads both datasets and writes the figure above to `datasets/preview.png`. It does not need model weights.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install numpy matplotlib
python datasets/load_example.py
```

### What else you need for training and deployment

- **Training:** In the same environment, run `python -m pip install -r nazori/requirements.txt`. The [GPU training guide](nazori/llm/README.md) assumes separate access to the training corpora and original English swipes.
- **iOS:** The [build instructions](nazori-ios/README.md) require `reader.bin`, `model.gguf`, `vocab.bin` and `lexicon.bin` in `nazori-ios/Model/`. Neither trained weights nor app builds are included.
- **Reproducing historical results:** The public records omit timestamps and device metadata that the original evaluation scripts expect. Those scripts need adaptation. Links to local `data/` and `results/` directories in the notes do not resolve in this release. Earlier iOS comparisons replayed my swipes on a simulator and used different model and input combinations across experiments.

## Model and experiment IDs

The keyboard and the final evaluation use different decoding settings with identical weights. Check both the experiment ID and the directory name when comparing runs.

| Configuration | Experiment ID | Weights directory | Difference |
|---|---|---|---|
| Optimized iPhone keyboard | Device preset | `Mall_EC1` | Skip lookup for a leading reading of 15 kana or more |
| Final evaluation | `X` | `Mall_EC1` | Beam width 16, score margin 6; keep lookup for long inputs |
| Wider search | `X_wide` | `Mall_EC1` | Beam width 32, effectively no score pruning |
| Previous baseline | `S` | `S_phone` | December 16 baseline converted for mobile |
| Early mobile version | `R3_G` + `LL1` | `R3_G` | Configuration tested on December 17 |
| Longer encoder training | `EC2` | `X_EC2` | 38,400 additional training steps from `EC1` |
| Personalization | `EC1_pr` | `X_EC1pr` | Encoder fine-tuned with 297 additional practice strokes from the same user |

`EC1` is the gesture encoder fine-tuned on data including conversational text. `Mall` averages the language model and projection layer weights from four checkpoints: two trained on general text (`R3_G`, `R4_G`) and two that also used dialogue (`C1`, `C1w`). Each contributes 25%, so the phone runs just one language model. The directory named `Mall` alone pairs it with the older `LL1` encoder.

<details>
<summary>Look up local model names and compare saved runs on a Mac</summary>

The tools expect weights under `nazori-ios/onphone/work/models/`. The label `現行キーボード版` refers to `Mall_EC1`. Saved synthetic comparisons use beam width 12 unless the ID has a suffix such as `+b16`. The recorded-input results above use width 16. The last two commands require local experiment results.

```bash
python3 nazori-ios/onphone/model_names.py
python3 nazori-ios/onphone/model_names.py --path 現行キーボード版
bash nazori-ios/onphone/sel.sh
python3 nazori-ios/onphone/hits.py 初期の端末版 現行キーボード版
```

</details>

## Repository guide

| Directory | Contents |
|---|---|
| [`nazori-ios/`](nazori-ios/) | Swift keyboard and on-device inference |
| [`nazori/llm/`](nazori/llm/) | Training, evaluation, cascade comparisons, single-stroke input and synthetic gestures |
| [`nazori/decoder/`](nazori/decoder/) | Training-free SHARK2 baseline and CTC models |
| [`nazori/common/`](nazori/common/) | Keyboard layouts, kana and romaji conversion, gesture synthesis |
| [`nazori/rq1/`](nazori/rq1/) | Comparing swipe ambiguity in romanized Japanese and English |
| [`nazori/webapp/`](nazori/webapp/) | Web app for recording gestures and demonstrating recognition |
| [`datasets/`](datasets/) | Recorded and synthetic data, plus an example loader |
| [`reports/`](reports/) | Experiments, error analysis and literature reviews |

## Licenses and credits

The original code and documentation are available under the [MIT license](LICENSE). The recorded gestures are available under [CC BY 4.0](datasets/japanese-swipe-p01/LICENSE-CC-BY-4.0.txt). Prompts, synthetic data and bundled libraries retain their respective terms. See the [dataset credits](datasets/README.md#出典とライセンス) for attribution by subset.

| Source | License | Use |
|---|---|---|
| Tanaka Corpus and [Tatoeba](https://tatoeba.org) | CC BY 2.0 FR | Japanese training sentences and prompts in `nazori/webapp/sentences*.json` and `datasets/` |
| [zenz-v2.5](https://huggingface.co/Miwa-Keita/zenz-v2.5-small) | CC BY-SA 4.0 | Base Japanese language model; weights not included |
| [FUTO Swipe](https://huggingface.co/datasets/futo-org/swipe.futo.org) | [MIT](datasets/japanese-swipe-stitched/LICENSE-FUTO-swipe.txt) | English swipes for encoder pretraining and stitched gestures |
| [RealPersonaChat](https://github.com/nu-dialogue/real-persona-chat) | CC BY-SA 4.0 | Dialogue for fine-tuning and a subset of prompts |
| [llama.cpp](https://github.com/ggml-org/llama.cpp) b4846 | [MIT](nazori-ios/Frameworks/LICENSE-llama.cpp.txt) | On-device inference, bundled in `nazori-ios/Frameworks/` |
