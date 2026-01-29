# 한국어 구문분석 + Glossing 시스템

한국어 문장을 형태소 분석, 의존 구조 파싱, 구문 스팬 추출, 영어 Glossing까지 수행하는 통합 NLP 시스템입니다.

## 📁 프로젝트 구조

리팩토링을 통해 모듈별로 분리된 구조:

```
korean_final/
├── app.py                  # 메인 Streamlit 애플리케이션
├── config.py               # 설정 및 상수
├── utils.py                # 유틸리티 함수 (시드, 디바이스 설정 등)
├── model_loader.py         # 모델 로더 (SuPar, Kiwi, BERT, CE, OpenAI)
├── gloss_rules.py          # Glossing 규칙 사전
├── data_classes.py         # 데이터 클래스 (RelationSets, DependencyGraph 등)
├── syntax_analyzer.py      # 구문 분석 함수
├── glossing.py             # Glossing 파이프라인
├── visualization.py        # HTML 시각화 렌더링
├── iamtest.py             # 원본 파일 (참고용)
└── README.md              # 이 파일
```

## 🚀 실행 방법

### 1. 환경 설정

```bash
# 필수 패키지 설치
pip install streamlit torch transformers kiwipiepy supar openai python-dotenv huggingface-hub joblib pandas numpy
```

### 2. 환경 변수 설정

`.env` 파일 생성:

```env
OPENAI_API_KEY=your_openai_api_key_here
```

### 3. 모델 파일 준비

다음 파일들이 필요합니다:
- `gloss_dict.pkl` - Gloss 사전
- `model_3_to_1/` - POS 태거 모델
- `le_joint.pkl` - LabelEncoder
- `klue_roberta_ce_listwise_llrd/` - Cross-Encoder 모델

### 4. 실행

```bash
streamlit run app.py
```

## 📦 모듈 설명

### `config.py`
- 환경 변수, 모델 경로, 디바이스 설정 등 전역 상수
- POS 태그 매핑 (한국어/영어)

### `utils.py`
- `set_seed()`: 랜덤 시드 설정
- `allow_pickle_load()`: PyTorch 2.6 호환성 패치
- `get_device()`: 디바이스 설정

### `model_loader.py`
모델 로딩 함수들:
- `load_resources()`: SuPar parser + Kiwi
- `load_pos_model()`: POS 태거
- `load_ce_model()`: Cross-Encoder
- `load_openai_client()`: OpenAI API 클라이언트
- `load_gloss_pickle()`: Gloss 사전

### `gloss_rules.py`
Glossing 규칙 사전:
- `RULE_FORM_POS`: (형태, POS) → Gloss 매핑
- `RULE_REGEX_POS`: 정규식 기반 규칙
- `COMPOUND_JKB_TO`: 복합 형태 규칙

### `data_classes.py`
핵심 데이터 구조:
- `RelationSets`: 의존 관계 집합
- `MorphTags`: 형태소 태그
- `SpanLabels`: 스팬 레이블
- `EojeolGroup`: 어절 그룹 정보
- `DependencyGraph`: 의존 구조 그래프 (캐싱 포함)
- `MorphAnalyzer`: 형태소 분석 헬퍼
- `QuotationDetector`: 인용 탐지
- `ClauseExtractor`: 절 추출
- `KoreanSpanExtractor`: 구문 스팬 추출기

### `syntax_analyzer.py`
구문 분석 함수들:
- `kiwi_morphs()`: 형태소 분석
- `parse_dep()`: 의존 구조 파싱
- `group_by_eojeol()`: 어절 그룹핑
- `collapse_to_eojeol_arcs_obj()`: 형태소→어절 변환
- `extract_spans_eojeol_ej()`: 스팬 추출
- `map_eojeol_spans_to_morph()`: 어절→형태소 매핑

### `glossing.py`
Glossing 파이프라인:
- `rule_gloss()`: 규칙 기반 Glossing
- `bert_pos()`: BERT POS 태깅
- `select_best_gloss_ce()`: Cross-Encoder 기반 선택
- `openai_pick_from_candidates()`: LLM 후보 선택
- `openai_generate_gloss()`: LLM Gloss 생성
- `gloss_sequence_from_tokens()`: 전체 파이프라인

### `visualization.py`
HTML 시각화:
- `render_phrase_bars()`: 구/절 바 렌더링
- 다크 모드 테마, 12가지 색상 팔레트

### `app.py`
메인 Streamlit 애플리케이션:
- UI 구성 (사이드바, 입력창)
- 전체 분석 파이프라인 통합
- 결과 시각화

## 🔄 분석 파이프라인

```
입력 문장
    ↓
[1] 형태소 분석 (Kiwi)
    ↓
[2] 의존 구조 파싱 (SuPar)
    ↓
[3] 어절 그룹핑
    ↓
[4] 형태소→어절 변환
    ↓
[5] 구문 스팬 추출
    ↓
[6] Glossing (규칙 → 사전 → CE → LLM)
    ↓
[7] HTML 시각화
    ↓
출력 (Streamlit)
```

## 🎨 Glossing 전략

다단계 계층적 폴백:

1. **복합 규칙**: n-gram 패턴 매칭
2. **단순 규칙**: (형태, POS) 기반
3. **사전 검색**: Form/Lemma 기반
4. **Cross-Encoder**: 후보 점수 계산 + 신뢰도 필터링
5. **LLM 폴백**:
   - 후보 선택 (candidates 있을 때)
   - Gloss 생성 (candidates 없을 때)

## 📊 지원 기능

- ✅ 형태소 분석 (Kiwi)
- ✅ 의존 구조 파싱 (SuPar)
- ✅ 어절 단위 분석
- ✅ 주절/종속절 탐지
- ✅ 주어/목적어/동사구 추출
- ✅ 직접/간접 인용 탐지
- ✅ 관형절/부사절 추출
- ✅ 다단계 Glossing (규칙/사전/ML/LLM)
- ✅ 다크 모드 HTML 시각화

## 🛠️ 요구사항

- Python 3.8+
- CUDA (GPU 권장)
- PyTorch 2.0+
- Streamlit
- Transformers
- OpenAI API key (LLM 사용 시)

## 📝 라이선스

이 프로젝트는 교육 및 연구 목적으로 제작되었습니다.

## 👤 작성자

원본 파일(`iamtest.py`)을 모듈별로 리팩토링하여 관리 가능한 구조로 재구성했습니다.
