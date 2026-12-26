# crownscope

생성형 AI로 대량 생산된 것처럼 보이는 한국어 블로그 글과 쇼핑 리뷰의 순위를 매기고, 모든 점수의 근거를 보여 줍니다. 여러 게시물에 재사용된 같은 이미지나 동영상도 찾습니다([이미지와 동영상](#이미지와-동영상)).
사람이 검토할 항목을 고르는 선별 도구이며, 저자 판별기가 아닙니다. 판정을 내리지 않습니다.

🌐 [English README](README.md) · 쇼케이스 사이트(English, 한국어, 日本語, 简体中文, 繁體中文): <https://crownscope.codeforlife.dev>

## 현황

초기 단계입니다. [PyPI](https://pypi.org/project/crownscope/)에 올라 있으며 라이선스는 Apache License 2.0입니다. Python 3.10 이상이
필요하고 Linux, macOS, Windows에서 시험합니다.

```
pip install crownscope             # 코어: PyYAML만 필요
pip install "crownscope[media]"    # + 이미지·동영상 미디어 신호(동영상은 ffmpeg 필요)
pip install "crownscope[embed]"    # + 문장 임베딩
pip install "crownscope[model]"    # + 언어 모델 신호
```

아직 배포하지 않은 저장소의 최신 상태를 설치하려면 `pip install git+https://github.com/zafrem/crownscope`를 씁니다.

**라벨이 붙은 실제 한국어 대량 생성 게시물로는 아직 평가하지 않았습니다.** 기본 팩(`blog`, `shopping`)의 가중치, 임계값, 기준값은
임시값입니다. 쇼케이스 사이트의 수치는 대부분 도구를 시험하려고 만든 합성 데이터에서 나온 것입니다. 공개 데이터로 한 소규모 점검에서는
Qwen2.5 0.5B와 1.5B의 `ppl`이 약한 신호였고 한 데이터에서는 방향이 반대였습니다. 실제 네이버 쇼핑 리뷰 1,500건(`shopping` 팩)에서는
모두 500자 미만이라 오탐이 0건이었고, 500자 이상 한국어 120건(KLUE-MRC 대 단독 LLM 뉴스·페르소나)에서는 학습 전 `blog` 팩의
ROC-AUC가 0.68(`novelty` 추가 시 0.74)이었지만 모든 문서가 `low` 등급에 머물렀습니다. `media`는 합성 영상과 실제 사진 14장·동영상 8편으로
측정했습니다(오탐 0%, 사진 재현율 양호, 앞부분을 잘라낸 뒤에도 찾은 영상은 8편 중 2편).

## 사용

```python
from crownscope import Detector

result = Detector(pack="shopping").analyze(text)   # Result: 등급, 점수, 신호별 기여, 근거
```

```
# CSV 순위 매기기. --cumulative는 클러스터, 앞선 문서 재채점, 작성자별 보고서를 더합니다
crownscope analyze reviews.csv --pack shopping --cumulative --report-by author

# 라벨 파일로 팩 측정하기. 신호 그룹을 하나씩 빼며 확인합니다
crownscope evaluate labeled.csv --pack shopping --cumulative --ablation

# 라벨링할 표본을 층화 추출하고, 라벨을 붙인 시트를 점검하기
crownscope label sample posts.jsonl -o sheet.csv -n 300
crownscope label check sheet.csv

# 문체(style) 특징도 하나씩 점검하기. 이 데이터에서 값이 움직이는지, 팩이 가정한 방향이 맞는지 봅니다
crownscope evaluate labeled.csv --pack blog --features

# 라벨 파일에서 가중치와 임계값 학습하기. 교차 검증 포함
# --fit-style을 붙이면 style 내부 특징의 범위(lo/hi)와 가중치도 폴드마다 함께 보정합니다
crownscope fit labeled.csv --pack shopping --cumulative --fit-style -o shopping-fitted.yml
```

출력에는 ID, 메타데이터, 점수, 신호, 근거만 있고 문서 원문은 없습니다. Excel로 저장한 한국어 CSV는 `--encoding cp949`로 읽습니다.

## 신호

명세의 신호 열한 개를 모두 구현했습니다. 실행할 수 없는 신호는 평균에서 제외되고 이유를 밝히며, 0으로 치지 않습니다.
500자 미만의 글은 중복이나 반복된 구성이 발견되지 않으면 점수를 매기지 않습니다.

| 신호 | 보는 것 | 필요한 것 | 상태 |
| --- | --- | --- | --- |
| `pattern` | 링크, 전화번호, 홍보 문구, 협찬 고지 ([검출 항목](#광고-패턴)) | 없음 | 구현됨 |
| `style` | 반복, 어휘 다양성, 문장 리듬, 판에 박힌 문구, 한국어 문장 종결, 번역투 | 없음 | 구현됨 |
| `near_dup` | 창 안의 거의 같은 문서(MinHash, LSH) | 스트림 | 구현됨 |
| `structure` | 반복되는 구성 | 스트림 | 구현됨 |
| `novelty` | 빌려 온 내용, 빠진 사실, 선택적으로 바꿔 쓴 문장 | 스트림, 모델은 선택 | 구현됨 |
| `embed_sim` | 의미로 찾는 바꿔 쓴 복사본 | 스트림, 임베딩 모델(`sentence-transformers`, `ollama`, `gemini`) | 구현됨 |
| `ppl` | 언어 모델에게 글이 얼마나 예측 가능한지 | 언어 모델 | 구현됨, 첫 한국어 시험에서는 약한 신호 |
| `burst` | 문장마다 달라지는 예측 가능성의 변동 | 언어 모델 | 구현됨, 아직 평가 전 |
| `fast_detect` | 확률 곡률(Fast-DetectGPT 방식) | 언어 모델 | 구현됨, 아직 평가 전 |
| `binoculars` | 관찰자/수행자 퍼플렉시티 비율 | 토크나이저가 같은 모델 두 개 | 구현됨, 아직 평가 전 |
| `media` | 창 안의 다른 문서도 쓰는 이미지와 동영상 | 스트림, `meta.media`, Pillow(동영상은 ffmpeg) | 구현됨, 실제 게시물로는 아직 평가 전, 합성 영상과 소규모 실제 사진·동영상으로 측정함(포지 저장소의 `docs/media-evaluation.md`) |
| `cadence` | 창 안의 동일 작성자 고속 발행(버스트) 속도 | 스트림, `meta.author`, 타임스탬프 | 구현됨 (모델 불필요) |

`embed_sim`, `ppl`, `burst`, `fast_detect`, `binoculars`, `media`, `cadence`는 기본 팩에서 꺼져 있습니다. 팩의 `signals`와 `weights`에 넣고
옵션에 모델을 지정하면 켜지며, 그렇지 않으면 아무것도 내려받거나 불러오지 않습니다.

## 광고 패턴

`pattern` 신호는 팩마다 들어 있는 한국어용 규칙 모음입니다.

- **링크:** 전체 주소와 `www.` 주소, `http` 없는 단축·스토어 링크(`coupa.ng`, `smartstore.naver.com`, `bit.ly` 등)
- **연락처:** 휴대전화, 대표번호(`1588-1234`), 국제 전화번호, 이메일, 메신저·SNS 계정, 계좌번호
- **사업 정보:** 사업자등록번호, 추천인 코드
- **홍보:** 선착순·타임세일·"프로필 링크" 같은 문구, 해시태그 5개 이상 나열
- **협찬:** 제휴 마케팅, 무상 제공 등의 표시 문구

사람이 쓴 글에서는 네이버 쇼핑 리뷰 4,778건 중 `shopping` 팩 0.44%(`blog` 팩 0.38%), KLUE 지문 100건 중 2건에 반응했습니다.
오탐만 점검한 것이며, 실제 광고를 얼마나 잡는지는 측정하지 않았습니다. 팩을 복사해 `lists`에서 규칙을 바꾸거나 추가할 수 있습니다.

## 이미지와 동영상

`media` 신호는 글을 매번 다시 써도 **여러 게시물에 재사용된 같은 사진이나 영상**을 찾습니다. 이미지나 동영상이 AI로
만들어졌는지는 **판별하지 않습니다**.

1. 이미지와, 동영상에서 뽑은 프레임(첫 프레임, 장면 전환, 최소 8초에 하나)마다 64비트 지문을 만듭니다. 지문만 남기고
   파일은 보관하지 않습니다.
2. 6비트 이내로 다른 지문은 일치로 보며, 좌우 반전한 복사본도 포함합니다. 동영상은 일치하는 프레임이 2개 있어야 합니다.
3. 창 안에서 같은 미디어를 쓰는 다른 게시물이 많을수록 점수가 오릅니다. 하나면 0.33, 둘이면 0.67, 셋 이상이면 1.00이며,
   근거에 해당 게시물이 나옵니다.

모델은 필요 없지만 기본 팩에서는 꺼져 있습니다. 이미지는 `media` 추가 설치(Pillow), 동영상은 ffmpeg도 필요합니다.

```python
# make_pack.py: 기본 blog 팩을 복사해 media 신호를 켭니다
from importlib import resources
import yaml

pack = yaml.safe_load(resources.files("crownscope.packs").joinpath("blog.yml").read_text(encoding="utf-8"))
pack["signals"].append("media")
for band in pack["weights"].values():
    band["media"] = 0.3  # 학습하지 않은 임시 가중치
with open("blog-media.yml", "w", encoding="utf-8") as f:
    yaml.safe_dump(pack, f, allow_unicode=True, sort_keys=False)
```

```
python make_pack.py
# posts.csv의 열은 id,text,media이며, 한 칸에 여러 파일은 |로 구분합니다
crownscope analyze posts.csv --pack blog-media.yml --cumulative --media-root photos
```

파이썬에서는 세션에 추가하는 문서에 `meta["media"]`로 파일(경로, 또는 직접 계산한 해시)을 붙입니다.

기본 설정으로 공개 사진 14장과 공개 동영상 8편에서 측정한 결과이며, 실제 게시물 평가가 아닙니다.

| 변형한 복사본 | 이미지 탐지 | 동영상 탐지 |
| --- | ---: | ---: |
| 크기 조정·재압축·재인코딩 | 100% | 88% |
| 좌우 반전 | 93% | 75% |
| 밝게 | 86% | 시험 안 함 |
| 모서리 워터마크 | 100% | 시험 안 함 |
| 앞부분 잘라내기 | 시험 안 함 | 25% |
| 85%로 자르기 | 7% | 0% |
| 5도 회전 | 14% | 시험 안 함 |

무관한 파일끼리 일치한 경우는 없었습니다. 자르거나 회전한 복사본은 대부분 놓치며, 앞부분을 잘라낸 영상은 주로 장면
전환이 있을 때 찾습니다. 스톡 사진이나 로고는 `lists.media_ignore`에 넣지 않으면 재사용으로 보입니다.

## 번역

이 한국어 README와 쇼케이스 사이트의 일본어·중국어 문장은 AI 어시스턴트가 썼으며 원어민 검수를 거치지 않았습니다.

라벨 데이터, 테스트, 명세는 비공개 저장소 `crownscope-forge`에 있습니다.

---

참고: [codeforlife.dev](https://codeforlife.dev/) · [소개](https://codeforlife.dev/about/) · [privyscope 글 (KO)](https://codeforlife.dev/ner-%ea%b0%9c%ec%9d%b8%ec%a0%95%eb%b3%b4-%eb%b9%84%ec%8b%9d%eb%b3%84%ed%99%94-%ea%b8%b0%ec%88%a0-openai-privacy-filter-privyscope/) ([EN](https://codeforlife.dev/ner-based-pii-openai-privacy-filter-analysis/))
