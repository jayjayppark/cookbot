import os
import json
from typing import List, Dict, Optional
import warnings
warnings.filterwarnings("ignore")

# Pinecone 관련 import
from pinecone import Pinecone, ServerlessSpec
from langchain_pinecone import PineconeVectorStore

# LangChain 관련 import
from langchain_upstage import ChatUpstage, UpstageEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser, JsonOutputParser
from langchain_core.runnables import RunnablePassthrough, Runnable
from langchain_core.documents import Document
from pydantic import BaseModel, Field

# 환경 변수 로드
from dotenv import load_dotenv
load_dotenv()

# ============================================
# 구조화된 쿼리 모델 정의
# ============================================

class RecipeQuery(BaseModel):
    query_type: str
    main_dish: Optional[str] = None
    preferred_ingredients: List[str] = Field(default_factory=list)
    excluded_ingredients: List[str] = Field(default_factory=list)
    cooking_method: Optional[str] = None
    difficulty: Optional[str] = None
    cooking_time: Optional[str] = None
    dietary_restrictions: List[str] = Field(default_factory=list)

class SmartRetriever(Runnable):
    """LLM 기반 쿼리 추출 리트리버"""
    
    def __init__(self, vector_store, llm):
        super().__init__()
        self.vector_store = vector_store
        self.llm = llm
        
        print("🎯 LLM 기반 SmartRetriever 초기화 완료!")
    
    def invoke(self, input_data, config=None):
        """LangChain Runnable 인터페이스 구현"""
        if isinstance(input_data, str):
            return self.get_relevant_documents(input_data)
        elif isinstance(input_data, dict) and "question" in input_data:
            return self.get_relevant_documents(input_data["question"])
        else:
            return self.get_relevant_documents(str(input_data))
    
    def get_relevant_documents(self, question: str) -> List[Document]:
        """LLM 기반 스마트 문서 검색"""
        
        # 1단계: LLM으로 쿼리 추출
        query_info = self.extract_query_info(question)
        
        # 2단계: 추출된 정보로 검색 수행
        if query_info.query_type == "recommendation":
            print(f"🎯 추천 모드: k=3, 다양성 우선")
            return self.recommendation_search(question, query_info, k=3)
        else:
            print(f"🔍 구체적 레시피 모드: k=1, 정확도 우선")
            return self.specific_recipe_search(question, query_info, k=1)
    
    def extract_query_info(self, question: str) -> RecipeQuery:
        """LLM을 이용한 쿼리 정보 추출"""
        
        extraction_prompt = ChatPromptTemplate.from_messages([
            ("system", """당신은 요리 질문 분석 전문가입니다.
사용자의 질문을 분석하여 다음 정보를 JSON 형태로 추출해주세요.

추출할 정보:
1. query_type: "recommendation" (추천 요청) 또는 "specific_recipe" (특정 레시피 요청)
2. main_dish: 구체적인 요리명 (예: "김치찌개", "불고기") 또는 null
3. preferred_ingredients: 선호하는 재료들 (배열)
4. excluded_ingredients: 제외할 재료들 (배열)
5. cooking_method: 조리 방법 (예: "볶기", "끓이기") 또는 null
6. difficulty: 난이도 (예: "쉬움", "보통", "어려움") 또는 null
7. cooking_time: 조리 시간 (예: "15분", "30분") 또는 null
8. dietary_restrictions: 식이 제한사항 (예: ["매운거 빼고", "아이가 먹을 수 있는"]) (배열)

판단 기준:
- "추천", "뭐 먹을까", "골라줘" 등 → recommendation
- "만드는 법", "레시피", "어떻게" + 구체적 요리명 → specific_recipe
- "안들어간", "빼고", "제외" → excluded_ingredients
- "매운거 빼고", "아이가 먹을" → dietary_restrictions

JSON 형태로만 답변해주세요."""),
            
            ("human", "질문: {question}")
        ])
        
        # JSON 파서 설정
        parser = JsonOutputParser(pydantic_object=RecipeQuery)
        chain = extraction_prompt | self.llm | parser
        
        try:
            result = chain.invoke({"question": question})
            safe_result = {
                "query_type": result.get("query_type", "specific_recipe"),
                "main_dish": result.get("main_dish"),
                "preferred_ingredients": result.get("preferred_ingredients") or [],
                "excluded_ingredients": result.get("excluded_ingredients") or [],
                "cooking_method": result.get("cooking_method"),
                "difficulty": result.get("difficulty"),
                "cooking_time": result.get("cooking_time"),
                "dietary_restrictions": result.get("dietary_restrictions") or []
            }
            query_info = RecipeQuery(**safe_result)
            
            print(f"   🧠 LLM 분석 결과:")
            print(f"      유형: {query_info.query_type}")
            if query_info.main_dish:
                print(f"      요리: {query_info.main_dish}")
            if query_info.excluded_ingredients:
                print(f"      제외 재료: {query_info.excluded_ingredients}")
            if query_info.dietary_restrictions:
                print(f"      식이 제한: {query_info.dietary_restrictions}")
            
            return query_info
            
        except Exception as e:
            print(f"   ⚠️ 쿼리 추출 실패, 기본값 사용: {e}")
            return self.fallback_analysis(question)
    
    def fallback_analysis(self, question: str) -> RecipeQuery:
        """폴백: 간단한 키워드 기반 분석"""
        question_lower = question.lower()
        
        # 추천 vs 구체적 판단
        recommendation_keywords = ["추천", "뭐", "골라", "좋은", "어떤"]
        is_recommendation = any(kw in question_lower for kw in recommendation_keywords)
        
        query_type = "recommendation" if is_recommendation else "specific_recipe"
        
        return RecipeQuery(
            query_type=query_type,
            main_dish=None,
            preferred_ingredients=[],
            excluded_ingredients=[],
            dietary_restrictions=[]
        )
    
    def recommendation_search(self, question: str, query_info: RecipeQuery, k: int) -> List[Document]:
        """추천 검색 (다양성 중심, 제외 키워드 필터링 포함)"""
        
        # LLM으로 검색 쿼리 생성
        search_query = self.generate_search_query(query_info, question)
        
        try:
            print(f"   🔍 최적화된 검색 쿼리: '{search_query}'")
            
            # 제외 키워드가 있으면 더 많은 후보를 검색
            fetch_k_multiplier = 4
            if query_info.excluded_ingredients or query_info.dietary_restrictions:
                fetch_k_multiplier = 8  # 제외 필터링을 위해 더 많은 후보 확보
            
            # MMR 검색으로 다양성 확보
            candidates = self.vector_store.max_marginal_relevance_search(
                search_query,
                k=k*2,  # 필터링을 고려해 여유분 확보
                fetch_k=k*fetch_k_multiplier,
                lambda_mult=0.7
            )
            
            # 제외 키워드 필터링
            if query_info.excluded_ingredients or query_info.dietary_restrictions:
                filtered_results = self.apply_exclusion_filter(candidates, query_info)
                candidates = filtered_results[:k]  # 필터링 후 k개만 선택
            else:
                candidates = candidates[:k]  # 제외할 것 없으면 그대로 k개
            
            categories = [doc.metadata.get('category', '기타') for doc in candidates]
            print(f"   ✅ 검색 완료: {categories}")
            
            return candidates
            
        except Exception as e:
            print(f"   ⚠️ MMR 검색 실패: {e}")
            return self.vector_store.similarity_search(search_query, k=k)
    
    def specific_recipe_search(self, question: str, query_info: RecipeQuery, k: int) -> List[Document]:
        """구체적 레시피 검색 (제외 키워드 필터링 포함)"""
        
        # LLM으로 검색 쿼리 생성
        search_query = self.generate_search_query(query_info, question)
        
        try:
            print(f"   🔍 최적화된 검색 쿼리: '{search_query}'")
            
            # 제외 키워드가 있으면 더 많은 후보를 검색
            search_k = k * 10 if query_info.excluded_ingredients or query_info.dietary_restrictions else k
            
            # 검색 실행
            results = self.vector_store.similarity_search(search_query, k=search_k)
            
            # 제외 키워드 필터링
            if query_info.excluded_ingredients or query_info.dietary_restrictions:
                filtered_results = self.apply_exclusion_filter(results, query_info)
                results = filtered_results[:k]  # 필터링 후 k개만 선택
            
            print(f"   📥 검색 결과 {len(results)}개")
            
            if results:
                print(f"   ✅ 선택된 레시피:")
                for i, doc in enumerate(results):
                    title = doc.metadata.get('title', '제목없음')
                    print(f"      {i+1}: {title}")
            
            return results
            
        except Exception as e:
            print(f"   ❌ 구체적 검색 실패: {e}")
            return []
    
    def apply_exclusion_filter(self, documents: List[Document], query_info: RecipeQuery) -> List[Document]:
        """제외 키워드로 필터링"""
        
        # 제외할 키워드들을 수집
        exclusion_keywords = []
        
        # 제외 재료 키워드 확장
        ingredient_map = {
            "매운거": ["매운", "매콤", "얼얼", "청양고추", "고추기름", "마라", "할라피뇨", "스파이시", "고춧가루"],
            "짠거": ["짠", "염분", "젓갈", "장아찌", "절임", "소금"],
            "단거": ["단", "설탕", "꿀", "시럽", "달콤", "당분"]
        }
        
        for excluded in query_info.excluded_ingredients:
            if excluded in ingredient_map:
                exclusion_keywords.extend(ingredient_map[excluded])
            else:
                exclusion_keywords.append(excluded)
        
        # 식이 제한사항도 추가
        for restriction in query_info.dietary_restrictions:
            if "매운" in restriction:
                exclusion_keywords.extend(ingredient_map["매운거"])
            elif "짠" in restriction:
                exclusion_keywords.extend(ingredient_map["짠거"])
            elif "단" in restriction:
                exclusion_keywords.extend(ingredient_map["단거"])
        
        if not exclusion_keywords:
            return documents
        
        print(f"   🚫 제외 키워드: {exclusion_keywords}")
        
        # 필터링 실행
        filtered_docs = []
        for doc in documents:
            title = doc.metadata.get('title', '').lower()
            content = doc.page_content.lower()
            
            # 제외 키워드가 포함되어 있는지 확인
            has_excluded = False
            for keyword in exclusion_keywords:
                if keyword.lower() in title or keyword.lower() in content:
                    has_excluded = True
                    break
            
            if not has_excluded:
                filtered_docs.append(doc)
        
        print(f"   ✅ 필터링 후: {len(filtered_docs)}개 레시피")
        return filtered_docs
    
    def generate_search_query(self, query_info: RecipeQuery, original_question: str) -> str:
        """LLM으로 Pinecone 검색에 최적화된 쿼리 생성"""
        
        query_generation_prompt = ChatPromptTemplate.from_messages([
            ("system", """당신은 레시피 검색 쿼리 최적화 전문가입니다.
사용자의 요구사항을 분석해서 Pinecone 벡터 검색에 가장 적합한 검색 쿼리를 생성해주세요.

원칙:
1. 부정적 표현보다는 긍정적 표현 사용
2. 구체적이고 명확한 키워드 사용  
3. 검색하고 싶은 내용에 집중
4. 한국어로 자연스럽게 작성
5. 따옴표나 특수문자는 사용하지 마세요

예시:
- "매운거 빼고 아이가 먹을 수 있는 음식" → "부드럽고 담백한 아이 음식 레시피"
- "간단한 요리 추천" → "간단한 요리 레시피"
- "김치찌개 만드는 법" → "김치찌개 레시피"

사용자 요구사항:
- 질문 유형: {query_type}
- 메인 요리: {main_dish}
- 선호 재료: {preferred_ingredients}
- 제외 재료: {excluded_ingredients}
- 조리 방법: {cooking_method}
- 난이도: {difficulty}
- 조리 시간: {cooking_time}
- 식이 제한: {dietary_restrictions}

최적화된 검색 쿼리만 답변해주세요."""),
            
            ("human", "원본 질문: {original_question}")
        ])
        
        try:
            chain = query_generation_prompt | self.llm | StrOutputParser()
            
            optimized_query = chain.invoke({
                "query_type": query_info.query_type,
                "main_dish": query_info.main_dish or "없음",
                "preferred_ingredients": query_info.preferred_ingredients or [],
                "excluded_ingredients": query_info.excluded_ingredients or [],
                "cooking_method": query_info.cooking_method or "없음",
                "difficulty": query_info.difficulty or "없음", 
                "cooking_time": query_info.cooking_time or "없음",
                "dietary_restrictions": query_info.dietary_restrictions or [],
                "original_question": original_question
            })
            
            # 따옴표 제거 및 정리
            cleaned_query = optimized_query.strip().strip('"').strip("'").strip()
            return cleaned_query
            
        except Exception as e:
            print(f"   ⚠️ 쿼리 생성 실패, 원본 사용: {e}")
            return original_question

class PineconeKADXRAGSystem:
    """LLM 기반 Pinecone RAG 시스템"""

    def __init__(self, index_name: str = "kadx-recipes"):
        # 환경 변수에서 API 키 로드
        self.upstage_key = os.getenv("UPSTAGE_API_KEY")
        self.pinecone_key = os.getenv("PINECONE_API_KEY")
        
        if not self.upstage_key or not self.pinecone_key:
            raise ValueError("""
❌ API 키가 설정되지 않았습니다!

다음을 확인해주세요:
1. .env 파일이 프로젝트 루트에 있는지 확인
2. .env 파일에 다음 내용이 있는지 확인:
   UPSTAGE_API_KEY=your_actual_key_here
   PINECONE_API_KEY=your_actual_key_here
3. .env 파일에 실제 API 키가 입력되어 있는지 확인
""")
        
        self.index_name = index_name
        
        print(f"🔑 API 키 확인 완료")
        
        # Pinecone 초기화
        self.pc = Pinecone(api_key=self.pinecone_key)
        
        # LangChain 구성요소 초기화
        self.llm = ChatUpstage(model="solar-pro")
        self.embeddings = UpstageEmbeddings(model="solar-embedding-1-large")
        
        # RAG 구성요소
        self.vector_store = None
        self.retriever = None
        self.chain = None
        self.index = None
        
        print("🤖 LLM 기반 KADX RAG 시스템 초기화 완료!")

    def connect_to_index(self):
        """기존 Pinecone 인덱스에 연결"""
        try:
            # 기존 인덱스 목록 확인
            existing_indexes = [index.name for index in self.pc.list_indexes()]
            
            if self.index_name not in existing_indexes:
                raise ValueError(f"❌ 인덱스 '{self.index_name}'를 찾을 수 없습니다. 먼저 데이터를 구축해주세요.")
            
            print(f"✅ 기존 인덱스 '{self.index_name}' 발견! 연결합니다.")
            self.index = self.pc.Index(self.index_name)
            
            # 인덱스 정보 확인
            stats = self.index.describe_index_stats()
            vector_count = stats.total_vector_count
            print(f"📊 벡터 수: {vector_count:,}개")
            
            if vector_count == 0:
                raise ValueError(f"❌ 인덱스가 비어있습니다. 데이터를 먼저 구축해주세요.")
            
            # 벡터 스토어 연결
            self.vector_store = PineconeVectorStore(
                index=self.index,
                embedding=self.embeddings,
                text_key="text"
            )
            
            return True
                
        except Exception as e:
            print(f"❌ 인덱스 연결 실패: {e}")
            return False

    def setup_smart_retriever(self):
        """LLM 기반 스마트 리트리버 설정"""
        if not self.vector_store:
            print("❌ 벡터 스토어가 설정되지 않았습니다")
            return False

        try:
            # LLM 접근 권한을 가진 SmartRetriever 생성
            self.retriever = SmartRetriever(self.vector_store, self.llm)
            
            print("✅ LLM 기반 스마트 리트리버 설정 완료!")
            print("   🧠 LLM 쿼리 추출: 자동 의도 분석")
            print("   🎯 스마트 검색: 추천/구체적 자동 분류")
            return True
        except Exception as e:
            print(f"❌ 리트리버 설정 실패: {e}")
            return False

    def create_rag_chain(self):
        """RAG 체인 생성"""
        print("🔗 RAG 체인 생성 중...")

        rag_prompt = ChatPromptTemplate.from_messages([
            ("system", """당신은 한국 요리 전문가이자 친근한 요리 도우미입니다.
사용자의 질문에 대해 제공된 레시피 정보를 바탕으로 정확하고 도움이 되는 답변을 해주세요.

답변 스타일:
✅ 존댓말로 친근하게 답변
✅ 재료와 조리과정을 명확히 구분하여 설명
✅ 조리팁과 대안 재료 제안
✅ 난이도와 소요시간 명시
✅ 추천 질문이면 여러 옵션을 간단히 소개
✅ 구체적 레시피 질문이면 상세한 조리법 제공

제공된 레시피 정보:
{context}"""),

            ("human", "{question}")
        ])

        self.chain = rag_prompt | self.llm | StrOutputParser()

        print("✅ RAG 체인 생성 완료!")
        return True

    def setup_system(self):
        """전체 시스템 설정"""
        print("🚀 LLM 기반 KADX RAG 시스템 설정 시작!")
        print("=" * 60)

        # 1. Pinecone 인덱스 연결
        if not self.connect_to_index():
            print("❌ Pinecone 인덱스 연결 실패")
            return self

        # 2. LLM 기반 스마트 리트리버 설정
        if not self.setup_smart_retriever():
            print("❌ 스마트 리트리버 설정 실패")
            return self

        # 3. RAG 체인 생성
        if not self.create_rag_chain():
            print("❌ RAG 체인 생성 실패")
            return self

        print("✅ LLM 기반 RAG 시스템 설정 완료!")
        print("=" * 60)
        return self

    def ask(self, question: str) -> str:
        """레시피 질문하기"""
        if not self.chain:
            return "❌ RAG 시스템이 초기화되지 않았습니다."

        try:
            print(f"\n💬 질문: {question}")
            print("-" * 50)
            
            # 1. LLM 기반 스마트 검색
            docs = self.retriever.get_relevant_documents(question)
            
            # 2. 문서 컨텍스트 생성
            context = "\n\n".join(doc.page_content for doc in docs)
            
            # 3. 최종 응답 생성
            response = self.chain.invoke({
                "context": context,
                "question": question
            })
            
            print("-" * 50)
            return response
        except Exception as e:
            print(f"❌ 질문 처리 중 오류 발생: {e}")
            return f"❌ 오류 발생: {e}"

    def get_index_info(self):
        """Pinecone 인덱스 정보 조회"""
        if not hasattr(self, 'index') or not self.index:
            return "❌ Pinecone 인덱스가 연결되지 않았습니다."
        
        try:
            stats = self.index.describe_index_stats()
            
            info = f"📊 Pinecone 인덱스 정보:\n"
            info += f"   • 인덱스 이름: {self.index_name}\n"
            info += f"   • 총 벡터 수: {stats.total_vector_count:,}개\n"
            info += f"   • 차원 수: 4096\n"
            info += f"   • 메트릭: cosine\n"
            
            return info
        except Exception as e:
            return f"❌ 인덱스 정보 조회 실패: {e}"

# 생성 함수
def create_rag_system(index_name: str = "kadx-recipes"):
    """LLM 기반 RAG 시스템 생성"""
    try:
        print("🔧 LLM 기반 RAG 시스템 생성 중...")
        
        rag_system = PineconeKADXRAGSystem(index_name)
        rag_system.setup_system()
        
        print("✅ LLM 기반 RAG 시스템 생성 완료!")
        return rag_system
        
    except Exception as e:
        print(f"❌ RAG 시스템 생성 실패: {e}")
        raise e

if __name__ == "__main__":
    print("🍳 LLM 기반 KADX Recipe RAG 시스템")
    rag = create_rag_system()
    print("🎯 시스템 준비 완료! rag.ask('질문') 으로 사용하세요.")