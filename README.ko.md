# crownscope

생성형 AI로 대량 생산된 것처럼 보이는 한국어 블로그 글과 쇼핑 리뷰의 순위를 매기고, 모든 점수의 근거를 보여 줍니다.
사람이 검토할 항목을 고르는 선별 도구이며, 저자 판별기가 아닙니다. 판정을 내리지 않습니다.

🌐 [English README](README.md) · 쇼케이스 사이트(English, 한국어, 日本語, 简体中文, 繁體中文): <https://crownscope.codeforlife.dev>

## 현황

초기 단계이며 **공개 배포 전**입니다. PyPI에 올라 있지 않습니다. 라이선스는 Apache License 2.0입니다. 소스에서 설치합니다.

```
pip install git+https://github.com/zafrem/crownscope             # 코어: PyYAML만 필요
pip install "crownscope[media] @ git+https://github.com/zafrem/crownscope"   # + 이미지·동영상 미디어 신호(동영상은 ffmpeg 필요)
pip install "crownscope[embed] @ git+https://github.com/zafrem/crownscope"   # + 문장 임베딩
pip install "crownscope[model] @ git+https://github.com/zafrem/crownscope"   # + 언어 모델 신호
```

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
crownscope fit labeled.csv --pack shopping --cumulative -o shopping-fitted.yml
```

출력에는 ID, 메타데이터, 점수, 신호, 근거만 있고 문서 원문은 없습니다. Excel로 저장한 한국어 CSV는 `--encoding cp949`로 읽습니다.

## 신호

명세의 신호 열한 개를 모두 구현했습니다. 실행할 수 없는 신호는 평균에서 제외되고 이유를 밝히며, 0으로 치지 않습니다.
500자 미만의 글은 중복이나 반복된 구성이 발견되지 않으면 점수를 매기지 않습니다.

| 신호 | 보는 것 | 필요한 것 | 상태 |
| --- | --- | --- | --- |
| `pattern` | 링크, 전화번호, 홍보 문구, 협찬 고지 | 없음 | 구현됨 |
| `style` | 반복, 어휘 다양성, 문장 리듬, 판에 박힌 문구, 한국어 문장 종결, 번역투 | 없음 | 구현됨 |
| `near_dup` | 창 안의 거의 같은 문서(MinHash, LSH) | 스트림 | 구현됨 |
| `structure` | 반복되는 구성 | 스트림 | 구현됨 |
| `novelty` | 빌려 온 내용, 빠진 사실, 선택적으로 바꿔 쓴 문장 | 스트림, 모델은 선택 | 구현됨 |
| `embed_sim` | 의미로 찾는 바꿔 쓴 복사본 | 스트림, 임베딩 모델 | 구현됨, 실제 모델로는 아직 실행하지 않음 |
| `ppl` | 언어 모델에게 글이 얼마나 예측 가능한지 | 언어 모델 | 구현됨, 첫 한국어 시험에서는 약한 신호 |
| `burst` | 문장마다 달라지는 예측 가능성의 변동 | 언어 모델 | 구현됨, 아직 평가 전 |
| `fast_detect` | 확률 곡률(Fast-DetectGPT 방식) | 언어 모델 | 구현됨, 아직 평가 전 |
| `binoculars` | 관찰자/수행자 퍼플렉시티 비율 | 토크나이저가 같은 모델 두 개 | 구현됨, 아직 평가 전 |
| `media` | 창 안의 다른 문서도 쓰는 이미지와 동영상 | 스트림, `meta.media`, Pillow(동영상은 ffmpeg) | 구현됨, 실제 게시물로는 아직 평가 전, 합성 영상과 소규모 실제 사진·동영상으로 측정함(포지 저장소의 `docs/media-evaluation.md`) |

`embed_sim`, `ppl`, `burst`, `fast_detect`, `binoculars`, `media`는 기본 팩에서 꺼져 있습니다. 팩의 `signals`와 `weights`에 넣고
옵션에 모델을 지정하면 켜지며, 그렇지 않으면 아무것도 내려받거나 불러오지 않습니다.

`media`는 모델이 필요 없습니다. 문서에 `meta["media"]`로 파일을 붙입니다(경로, 또는 직접 계산한 해시). `crownscope analyze`는
`media` 열(경로를 `|`로 구분)이나 키를 읽고, 상대 경로는 `--media-root`로 지정합니다. 파일은 보관하지 않고 64비트 지문만 남깁니다.
같은 사진이나 영상을 다시 쓰는 것을 찾을 뿐, 편집되었거나 AI가 만든 미디어를 가려내지는 않습니다. 잘라내기와 회전한
복사본은 놓치고(크기 조정·재압축·좌우 반전한 복사본은 찾고, 앞부분을 잘라낸 영상은 주로 장면 전환이 있을 때 찾습니다), 스톡 사진이나 로고는 `lists.media_ignore`에 넣지 않으면 재사용으로 보입니다.

## 번역

이 한국어 README와 쇼케이스 사이트의 일본어·중국어 문장은 AI 어시스턴트가 썼으며 원어민 검수를 거치지 않았습니다.

라벨 데이터, 테스트, 명세는 비공개 저장소 `crownscope-forge`에 있습니다.
