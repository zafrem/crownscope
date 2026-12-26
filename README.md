# crownscope

Ranks Korean blog posts and shopping reviews that look mass-produced with generative AI, and shows the evidence
behind every score. It can also find the same image or video reused across posts ([Images and videos](https://github.com/zafrem/crownscope#images-and-videos)).
It is a triage filter for human review, not an authorship detector: it never gives a verdict.

🌐 [한국어 README](https://github.com/zafrem/crownscope/blob/main/README.ko.md) · Showcase site (English, 한국어, 日本語, 简体中文, 繁體中文): <https://crownscope.codeforlife.dev>

## Status

Early. It is on [PyPI](https://pypi.org/project/crownscope/), licensed under the Apache License 2.0. It needs Python 3.10 or later
and is tested on Linux, macOS and Windows.

```
pip install crownscope             # core: PyYAML only
pip install "crownscope[media]"    # + image/video media signal (video also needs ffmpeg)
pip install "crownscope[embed]"    # + sentence embeddings
pip install "crownscope[model]"    # + language-model signals
```

To install the unreleased state of the repository: `pip install git+https://github.com/zafrem/crownscope`.

**Nothing has been evaluated on real labeled Korean bulk-abuse posts.** The weights, thresholds and reference values in the
bundled packs (`blog`, `shopping`) are placeholders. The figures on the showcase site are mostly from
synthetic sets used to test the tooling. Small public-dataset checks so far: `ppl` on Qwen2.5 0.5B and 1.5B was a weak signal and reversed
direction on one set; on 1,500 short real Naver shopping reviews (`shopping` pack) there were 0 false positives (all under
500 characters), and on 120 longer Korean texts (KLUE-MRC vs. standalone LLM news/personas) the unfitted `blog` pack reached
ROC-AUC 0.68 (0.74 with `novelty`) while grading all documents `low`; and `media` was checked on synthetic clips plus 14 real
photos and 8 real videos (0% false positives, strong photo recall; only 2 of the 8 videos still matched after their start was trimmed).

## Use

```python
from crownscope import Detector

result = Detector(pack="shopping").analyze(text)   # a Result: grade, score, per-signal contributions, evidence
```

```
# rank a CSV; --cumulative adds clusters, re-scoring of earlier documents and a per-author report
crownscope analyze reviews.csv --pack shopping --cumulative --report-by author

# measure a pack on labeled files, removing one signal group at a time
crownscope evaluate labeled.csv --pack shopping --cumulative --ablation

# draw a stratified sample to label, then check the labeled sheet
crownscope label sample posts.jsonl -o sheet.csv -n 300
crownscope label check sheet.csv

# also check each style feature: does it move on this set, and does it point the way the pack assumes?
crownscope evaluate labeled.csv --pack blog --features

# learn weights and thresholds from labeled files, with cross-validation
# add --fit-style to also calibrate style feature ramps (lo/hi) and weights inside each fold
crownscope fit labeled.csv --pack shopping --cumulative --fit-style -o shopping-fitted.yml
```

Output holds IDs, metadata, scores, signals and evidence, never the document text. Korean CSV saved in Excel can be
read with `--encoding cp949`.

## Signals

All eleven signals in the specification are built. A signal that cannot run is left out of the average and says why;
it is never counted as zero. Text under 500 characters gets no score unless a duplicate or repeated layout is found.

| Signal | Looks at | Needs | State |
| --- | --- | --- | --- |
| `pattern` | links, contact details, promotional phrases, sponsorship disclosures ([what it matches](#advertising-patterns)) | nothing | built |
| `style` | repetition, vocabulary variety, sentence rhythm, boilerplate, Korean sentence endings, translationese | nothing | built |
| `near_dup` | near-identical documents in the window (MinHash and LSH) | a stream | built |
| `structure` | repeated layout | a stream | built |
| `novelty` | borrowed content, missing facts, optionally paraphrases | a stream, model optional | built |
| `embed_sim` | paraphrased copies, by meaning | a stream, an embedding model (`sentence-transformers`, `ollama`, or `gemini`) | built |
| `ppl` | how predictable the text is to a language model | a language model | built, weak on a first Korean test |
| `burst` | sentence-to-sentence variation in predictability | a language model | built, not yet evaluated |
| `fast_detect` | probability curvature (Fast-DetectGPT style) | a language model | built, not yet evaluated |
| `binoculars` | observer/performer perplexity ratio | two models, one tokenizer | built, not yet evaluated |
| `media` | images and videos that other documents in the window also use | a stream, `meta.media`, Pillow (video: ffmpeg) | built, not yet evaluated on real posts; measured on synthetic clips and a small real photo/video sample (`docs/media-evaluation.md` in the forge repo) |
| `cadence` | author publishing burst rate in the window | a stream, `meta.author`, timestamps | built (model-free) |

`embed_sim`, `ppl`, `burst`, `fast_detect`, `binoculars`, `media` and `cadence` are disabled in the bundled packs. A pack enables one by
listing it in `signals` and `weights` and naming any model it needs in its options; nothing is downloaded or loaded otherwise.

## Advertising patterns

The `pattern` signal is a set of rules in each pack, for Korean text:

- **Links:** full and `www.` addresses, plus short and store links without `http` (`coupa.ng`, `smartstore.naver.com`, `bit.ly` and others).
- **Contacts:** mobile, toll-free (`1588-1234`) and international numbers, email, messenger and social handles, bank accounts.
- **Business:** business registration numbers and referral codes.
- **Promotion:** phrases such as limited offers, time sales, "link in profile" and runs of five or more hashtags.
- **Sponsorship:** disclosures such as affiliate programmes and products supplied for free.

On human text the rules flagged 0.44% of 4,778 Naver shopping reviews with the `shopping` pack (0.38% with `blog`) and
2 of 100 KLUE passages. That is a check for false alarms only; how much real advertising they catch has not been measured.
Rules can be changed or added in a copy of a pack under `lists`.

## Images and videos

The `media` signal finds the **same photo or clip reused across posts**, even when the words are rewritten each time.
It does **not** tell whether an image or video was made by AI.

1. Each image, and each sampled video frame (first frame, scene cuts, at least one every 8 seconds), becomes a 64-bit
   fingerprint. Only fingerprints are kept, never the files.
2. Fingerprints within 6 bits of each other match, including mirrored copies. Two videos need 2 matching frames.
3. A post's score rises with the number of other posts in the window using the same media: one gives 0.33, two 0.67,
   three or more 1.00. The evidence lists those posts.

It needs no model, but it is off in the bundled packs. Images need the `media` extra (Pillow); videos also need ffmpeg.

```python
# make_pack.py: copy the bundled blog pack and switch the media signal on
from importlib import resources
import yaml

pack = yaml.safe_load(resources.files("crownscope.packs").joinpath("blog.yml").read_text(encoding="utf-8"))
pack["signals"].append("media")
for band in pack["weights"].values():
    band["media"] = 0.3  # a placeholder weight, not a fitted one
with open("blog-media.yml", "w", encoding="utf-8") as f:
    yaml.safe_dump(pack, f, allow_unicode=True, sort_keys=False)
```

```
python make_pack.py
# posts.csv has the columns id,text,media; separate several files in one cell with |
crownscope analyze posts.csv --pack blog-media.yml --cumulative --media-root photos
```

In Python, attach files as `meta["media"]` (paths, or hashes you computed yourself) on documents added to a session.

Measured at the default settings on 14 public photos and 8 public videos, not on real posts:

| Altered copy | Images found | Videos found |
| --- | ---: | ---: |
| resized, re-compressed or re-encoded | 100% | 88% |
| mirrored | 93% | 75% |
| brightened | 86% | not tested |
| corner watermark | 100% | not tested |
| start trimmed | not tested | 25% |
| cropped to 85% | 7% | 0% |
| rotated 5 degrees | 14% | not tested |

No unrelated files matched. Cropped and rotated copies are mostly missed, and a trimmed video is found mainly when it
has scene cuts. A stock photo or logo looks like reuse unless it is listed in `lists.media_ignore`.

## Translations

The Korean README and the Japanese and Chinese text on the showcase site were written by an AI assistant and have
not been reviewed by native speakers.

Labeled data, tests and the specification live in the private `crownscope-forge` repository.

---

References: [codeforlife.dev](https://codeforlife.dev/) · [About](https://codeforlife.dev/about/) · [privyscope notes (EN)](https://codeforlife.dev/ner-based-pii-openai-privacy-filter-analysis/) ([KO](https://codeforlife.dev/ner-%ea%b0%9c%ec%9d%b8%ec%a0%95%eb%b3%b4-%eb%b9%84%ec%8b%9d%eb%b3%84%ed%99%94-%ea%b8%b0%ec%88%a0-openai-privacy-filter-privyscope/))
