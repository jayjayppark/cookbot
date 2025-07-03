# KADX Recipe RAG 챗봇

농식품 빅데이터 거래소(KADX) 레시피 데이터를 기반으로 한 지능형 요리 추천 챗봇입니다. LLM 기반 RAG(Retrieval-Augmented Generation) 시스템으로 사용자의 자연어 질문을 이해하고 맞춤형 레시피를 제공합니다.

## 프로젝트 소개

### 핵심 기능
- **지능형 의도 분석**: LLM이 사용자 질문을 자동으로 분석하여 "추천 요청"과 "구체적 레시피 요청"을 구분
- **적응형 검색 전략**: 질문 유형에 따라 다양성 중심(MMR) 또는 정확도 중심(유사도) 검색 자동 적용
- **고급 필터링**: "매운거 빼고", "아이가 먹을 수 있는" 등 자연어 제외 조건을 정확히 처리
- **쿼리 최적화**: LLM이 부정문을 긍정문으로 변환하여 검색 성능 향상

### 시스템 구조

#### 1. 데이터 준비 과정
```
KADX CSV 파일 (1000+ 레시피)
    ↓
10000recipe.com에서 조리순서 크롤링
    ↓  
텍스트를 4000자씩 청크로 분할 (overlap: 100)
    ↓
각 청크를 4096차원 벡터로 변환 (Upstage Solar Embedding)
    ↓
Pinecone 클라우드 데이터베이스에 저장
```

#### 2. 챗봇 동작 과정
```
사용자 질문 입력
    ↓
[1단계] LLM 쿼리 분석 (의도 파악 + 정보 추출)
    ↓
[2단계] 검색 모드 결정 (추천 vs 구체적 레시피)
    ↓
[3단계] 검색 쿼리 최적화 (LLM 기반)
    ↓
[4단계] 적응형 벡터 검색 실행
    ↓
[5단계] 제외 키워드 필터링
    ↓
[6단계] Solar Pro LLM이 자연스러운 답변 생성
    ↓
사용자에게 최종 답변 전달
```

### 핵심 기술 스택
- **벡터 DB**: Pinecone (Serverless, AWS us-east-1, cosine 메트릭)
- **임베딩**: Upstage Solar Embedding (solar-embedding-1-large, 4096차원)
- **LLM**: Upstage Solar Pro (한국어 특화)
- **웹 서버**: FastAPI
- **RAG 프레임워크**: LangChain
- **검색 알고리즘**: MMR (다양성) + Similarity Search (정확도)

### RAG 파이프라인 설계

#### 데이터 최적화
- **Chunk Size**: 4000 (레시피 전체 내용 포함)
- **Overlap**: 100 (문맥 연결성 유지)

#### 스마트 Retriever
- **LLM 기반 쿼리 분석**: RecipeQuery 모델로 구조화된 정보 추출
- **적응형 검색 전략**:
  - **추천 모드**: MMR 검색, k=3, fetch_k=k×4~8, λ=0.7 (다양성 중심)
  - **구체적 레시피 모드**: Similarity 검색, k=1, fetch_k=k×10 (정확도 중심)
- **지능형 필터링**: 제외 조건 시 키워드 확장 + 다단계 필터링

#### LLM 프롬프트 설계
```
당신은 한국 요리 전문가이자 친근한 요리 도우미입니다.
답변 스타일:
✅ 존댓말로 친근하게 답변
✅ 재료와 조리과정을 명확히 구분하여 설명
✅ 조리팁과 대안 재료 제안
✅ 난이도와 소요시간 명시
✅ 추천 질문이면 여러 옵션을 간단히 소개
✅ 구체적 레시피 질문이면 상세한 조리법 제공
```

## 사용법

### 배포된 서비스
**데모 사이트**: https://cookbot-taupe.vercel.app

### 로컬 실행 방법

#### 1. 환경 설정
**⚠️ 주의:  Python 3.12.7 버전과 Node.js가 필요합니다.**
```bash
# Windows
setup.bat

# Mac/Linux
pip install -r requirements.txt
```

#### 2. API 키 설정
`.env` 파일에 다음 내용 추가:
```env
UPSTAGE_API_KEY=your_upstage_api_key_here
PINECONE_API_KEY=your_pinecone_api_key_here
```

#### 3. 서버 실행
```bash
# Windows
run.bat

# Mac/Linux
python main.py
```

#### 4. 프론트엔드 설정 및 실행
```bash
# Node.js 패키지 설치
npm install

# 프론트엔드 개발 서버 실행
npm run dev
```

#### 5. 웹 인터페이스 접속
- **메인 웹 인터페이스**: https://cookbot-taupe.vercel.app
- **백엔드 API 문서**: http://localhost:8000/docs
- **시스템 상태 확인**: http://localhost:8000/health

## 📁 프로젝트 구조

```
BackEnd/
├── main.py                 # FastAPI 웹 서버
├── rag_system.py          # LLM 기반 RAG 시스템 핵심 로직
├── pineconeUpload.py   # 데이터 업로드 시스템 (실행 필요 X)
├── rag_evaluator.py    # 정성 평가 (pinecone dataset 기반)
├── ragas_rag_evaluator.py    # 정량 평가 (RAGAS 기반)
├── data/
│   └── 241226.csv         # KADX 레시피 원본 데이터
├── .env                   # API 키 설정 파일 (setup시 자동 생성)
├── requirements.txt       # Python 패키지 목록
├── setup.bat             # Windows 자동 환경 설정
├── run.bat               # Windows 서버 실행
├── test.bat              # Windows 테스트 실행
└── README.md             # 프로젝트 문서
```    

```
Frontend/                   # 프론트엔드 (Vue.js)
├── public/               # 정적 파일
├── src/
│   ├── assets/           # 스타일 및 리소스
│   │   ├── base.css      # 기본 CSS 변수
│   │   ├── main.css      # 메인 스타일
│   │   └── logo.svg      # 로고 파일
│   ├── components/
│   │   └── ingredient.vue # 재료 입력 컴포넌트
│   ├── App.vue           # 메인 채팅 인터페이스
│   └── main.js           # Vue 앱 진입점
├── .vscode/              # VS Code 설정
│   └── extensions.json   # 추천 확장프로그램
├── package.json          # Node.js 패키지 목록
├── package-lock.json     # 패키지 버전 잠금
├── vite.config.js        # Vite 설정 (포트 3000, API 프록시)
├── jsconfig.json         # JavaScript 설정
└── index.html            # HTML 템플릿
```

## 주요 특징

### 데이터
- **출처**: 농식품 빅데이터 거래소(KADX) 공식 레시피 데이터
- **규모**: 1000+ 한국 전통 및 현대 레시피
- **품질**: 10000recipe.com에서 크롤링한 상세 조리순서 포함

### 질문 유형 지원
- **레시피 요청**: "김치찌개 만드는 법", "불고기 레시피"
- **재료별 요리**: "돼지고기 들어간 요리", "감자 요리"
- **조건별 요리**: "초보자용", "15분 이내", "매운거 빼고"
- **상황별 추천**: "아이 반찬", "다이어트 음식", "간단한 안주"

### 답변 품질
- **정확성**: 실제 농식품 빅데이터 거래소 데이터 기반
- **실용성**: 구체적인 재료량과 조리순서 제공
- **친근함**: 한국어 특화 LLM으로 자연스러운 대화

## API 엔드포인트

- `POST /chat` - 메인 챗봇 대화
- `POST /search` - 레시피 검색
- `GET /health` - 시스템 상태 확인
- `GET /categories` - 카테고리 목록 조회
- `GET /stats` - 시스템 통계 정보

자세한 API 문서는 `/docs` 엔드포인트에서 확인할 수 있습니다.

## 시스템 아키텍처

이 프로젝트는 단순한 벡터 검색을 넘어서 **사용자의 의도를 이해하고 상황에 맞는 최적의 검색 전략을 적용하는 지능형 RAG 시스템**입니다. LLM을 활용한 쿼리 분석과 적응형 검색으로 사용자 경험을 크게 향상시켰습니다.