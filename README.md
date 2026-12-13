# crownscope

Ranks Korean blog posts and shopping reviews that look mass-produced with generative AI, and shows the evidence
behind every score. It is a triage filter for human review, not an authorship detector: it never gives a verdict.

🌐 [한국어 README](README.ko.md) · Showcase site (English, 한국어, 日本語, 简体中文, 繁體中文): <https://crownscope.codeforlife.dev>

## Status

Early and **not released**: it is not on PyPI. Licensed under the Apache License 2.0. Install from source:

```
pip install git+https://github.com/zafrem/crownscope             # core: PyYAML only
pip install "crownscope[media] @ git+https://github.com/zafrem/crownscope"   # + image/video media signal (video also needs ffmpeg)
pip install "crownscope[embed] @ git+https://github.com/zafrem/crownscope"   # + sentence embeddings
pip install "crownscope[model] @ git+https://github.com/zafrem/crownscope"   # + language-model signals
```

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
crownscope fit labeled.csv --pack shopping --cumulative -o shopping-fitted.yml
```

Output holds IDs, metadata, scores, signals and evidence, never the document text. Korean CSV saved in Excel can be
read with `--encoding cp949`.

## Signals

All eleven signals in the specification are built. A signal that cannot run is left out of the average and says why;
it is never counted as zero. Text under 500 characters gets no score unless a duplicate or repeated layout is found.

| Signal | Looks at | Needs | State |
| --- | --- | --- | --- |
| `pattern` | links, phone numbers, promotional phrases, sponsorship disclosures | nothing | built |
| `style` | repetition, vocabulary variety, sentence rhythm, boilerplate, Korean sentence endings, translationese | nothing | built |
| `near_dup` | near-identical documents in the window (MinHash and LSH) | a stream | built |
| `structure` | repeated layout | a stream | built |
| `novelty` | borrowed content, missing facts, optionally paraphrases | a stream, model optional | built |
| `embed_sim` | paraphrased copies, by meaning | a stream, an embedding model | built, not run with a real model |
| `ppl` | how predictable the text is to a language model | a language model | built, weak on a first Korean test |
| `burst` | sentence-to-sentence variation in predictability | a language model | built, not yet evaluated |
| `fast_detect` | probability curvature (Fast-DetectGPT style) | a language model | built, not yet evaluated |
| `binoculars` | observer/performer perplexity ratio | two models, one tokenizer | built, not yet evaluated |
| `media` | images and videos that other documents in the window also use | a stream, `meta.media`, Pillow (video: ffmpeg) | built, not yet evaluated on real posts; measured on synthetic clips and a small real photo/video sample (`docs/media-evaluation.md` in the forge repo) |

`embed_sim`, `ppl`, `burst`, `fast_detect`, `binoculars` and `media` are disabled in the bundled packs. A pack enables one by
listing it in `signals` and `weights` and naming any model it needs in its options; nothing is downloaded or loaded otherwise.

`media` needs no model. Attach files to a document as `meta["media"]` (paths, or hashes you computed yourself); `crownscope analyze`
reads a `media` column (paths separated by `|`) or key, with `--media-root` for relative paths. Only 64-bit fingerprints are
kept, never the files. It finds reuse of the same photo or clip, not edited or AI-generated media: cropped and rotated
copies are missed. Resized, re-compressed and mirrored copies are found; a trimmed video is found mainly when it has scene cuts.
Also, a stock photo or logo looks like reuse unless it is listed in `lists.media_ignore`.

## Translations

The Korean README and the Japanese and Chinese text on the showcase site were written by an AI assistant and have
not been reviewed by native speakers.

Labeled data, tests and the specification live in the private `crownscope-forge` repository.
