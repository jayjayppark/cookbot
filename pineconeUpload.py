# =====================================
# 📌 간단한 Pinecone 업로드 시스템 (조리순서만 크롤링)
# =====================================

# 기본 import
import os
import pandas as pd
import time
import getpass
import requests
from bs4 import BeautifulSoup
from typing import List, Dict
import warnings
warnings.filterwarnings("ignore")

# Pinecone 관련 import
from pinecone import Pinecone, ServerlessSpec
from langchain_pinecone import PineconeVectorStore
from langchain_upstage import UpstageEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter

# API Key 설정
def setup_api_keys():
    """Upstage와 Pinecone API Key 설정"""
    # Upstage API Key (임베딩용)
    if "UPSTAGE_API_KEY" not in os.environ or not os.environ["UPSTAGE_API_KEY"]:
        print("🔑 Upstage API Key가 필요합니다!")
        api_key = getpass.getpass("Upstage API Key를 입력하세요: ")
        os.environ["UPSTAGE_API_KEY"] = api_key
        print("✅ Upstage API Key 설정 완료!")

    # Pinecone API Key
    if "PINECONE_API_KEY" not in os.environ or not os.environ["PINECONE_API_KEY"]:
        print("🔑 Pinecone API Key가 필요합니다!")
        print("👉 https://app.pinecone.io/ 에서 발급받으세요")
        api_key = getpass.getpass("Pinecone API Key를 입력하세요: ")
        os.environ["PINECONE_API_KEY"] = api_key
        print("✅ Pinecone API Key 설정 완료!")

    return os.environ["UPSTAGE_API_KEY"], os.environ["PINECONE_API_KEY"]

# KADX 파서 클래스
class KADXParser:
    """KADX CSV 데이터 파싱 클래스"""

    def __init__(self, csv_file_path: str):
        self.csv_file_path = csv_file_path
        self.df = None

    def load_csv(self):
        """CSV 파일 로드"""
        try:
            self.df = pd.read_csv(self.csv_file_path, encoding='utf-8')
            print(f"✅ CSV 로드 완료: {len(self.df)}개 레시피")
            return True
        except UnicodeDecodeError:
            try:
                self.df = pd.read_csv(self.csv_file_path, encoding='cp949')
                print(f"✅ CSV 로드 완료: {len(self.df)}개 레시피")
                return True
            except Exception as e:
                print(f"❌ CSV 로드 실패: {e}")
                return False
        except Exception as e:
            print(f"❌ CSV 로드 실패: {e}")
            return False

    def parse_ingredients(self, ingredient_text: str) -> List[str]:
        """재료 텍스트 파싱"""
        if pd.isna(ingredient_text) or not ingredient_text:
            return []

        import re
        ingredients = re.split(r'[|,]', str(ingredient_text))
        cleaned_ingredients = []
        for ingredient in ingredients:
            ingredient = ingredient.strip()
            if ingredient and ingredient != '[재료]':
                cleaned_ingredients.append(ingredient)

        return cleaned_ingredients

    def extract_recipe_data(self, limit: int = None) -> List[Dict]:
        """KADX 데이터에서 레시피 정보 추출"""
        if self.df is None:
            return []

        recipes = []
        df_subset = self.df.head(limit) if limit else self.df

        for idx, row in df_subset.iterrows():
            try:
                recipe_data = {
                    'id': f"{row.get('RCP_SNO', idx)}",
                    'original_id': row.get('RCP_SNO', idx),
                    'title': row.get('RCP_TTL', '제목 없음'),
                    'category': row.get('CKG_KND_ACTO_NM', '기타'),
                    'cooking_method': row.get('CKG_MTH_ACTO_NM', '기타'),
                    'difficulty': row.get('CKG_DODF_NM', '보통'),
                    'time': row.get('CKG_TIME_NM', ''),
                    'servings': row.get('CKG_INBUN_NM', ''),
                    'description': row.get('CKG_IPDC', ''),
                    'raw_ingredients': row.get('CKG_MTRL_CN', ''),
                    'ingredients': self.parse_ingredients(row.get('CKG_MTRL_CN', '')),
                    'view_count': row.get('INQ_CNT', 0),
                    'image_url': row.get('RCP_IMG_URL', '')
                }
                recipes.append(recipe_data)
            except Exception as e:
                print(f"⚠️ 레시피 {idx} 파싱 중 오류: {e}")
                continue

        print(f"📊 {len(recipes)}개 레시피 데이터 추출 완료")
        return recipes

# 조리순서 전용 크롤러
class CookingStepsCrawler:
    """조리순서만 크롤링하는 클래스"""

    def __init__(self):
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36',
            'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8',
            'Accept-Language': 'ko-KR,ko;q=0.8,en-US;q=0.5,en;q=0.3',
            'Accept-Encoding': 'gzip, deflate',
            'Connection': 'keep-alive',
            'Upgrade-Insecure-Requests': '1',
        })

    def get_cooking_steps(self, recipe_id: str) -> Dict:
        """조리순서만 크롤링"""
        url = f"https://www.10000recipe.com/recipe/{recipe_id}"

        try:
            # 요청 간 딜레이 (서버 부하 방지)
            time.sleep(1)

            response = self.session.get(url, timeout=10)
            response.raise_for_status()

            soup = BeautifulSoup(response.content, 'html.parser')

            # 조리 순서만 추출
            cooking_steps = self.extract_cooking_steps(soup)

            return {
                'success': True,
                'cooking_steps': cooking_steps,
                'url': url
            }

        except requests.RequestException as e:
            print(f"⚠️ 레시피 {recipe_id} 요청 실패: {e}")
            return {'success': False, 'error': str(e), 'cooking_steps': []}
        except Exception as e:
            print(f"⚠️ 레시피 {recipe_id} 파싱 실패: {e}")
            return {'success': False, 'error': str(e), 'cooking_steps': []}

    def extract_cooking_steps(self, soup: BeautifulSoup) -> List[str]:
        """조리 순서 추출 (광고/도구 추천 제외)"""
        steps = []

        # 1순위: 구조화된 조리순서 (가장 정확)
        step_containers = soup.select('.view_step_cont .media-body')
        if step_containers:
            for i, step in enumerate(step_containers, 1):
                # 광고/도구 추천 부분 제거
                cleaned_step = self.clean_step_content(step)
                if cleaned_step and len(cleaned_step) > 5:
                    steps.append(f"{i}. {cleaned_step}")
            if steps:
                return steps

        # 2순위: 다른 조리순서 셀렉터들
        selectors = [
            '.view_step_cont',
            '.step_cont',
            'div[id*="stepDiv"]',
            'div[id*="stepdescr"]',
            '.recipe_step_cont'
        ]

        for selector in selectors:
            step_elements = soup.select(selector)
            if step_elements:
                for i, step in enumerate(step_elements, 1):
                    # 광고/도구 추천 부분 제거
                    cleaned_step = self.clean_step_content(step)
                    if cleaned_step and len(cleaned_step) > 10:
                        steps.append(f"{i}. {cleaned_step}")
                if steps:
                    break

        # 3순위: 일반 텍스트에서 패턴 찾기
        if not steps:
            cooking_section = soup.find('div', {'id': 'obx_recipe_step_start'})
            if cooking_section:
                all_text = cooking_section.get_text()
                import re
                numbered_steps = re.findall(r'(\d+)\.\s*([^0-9]{10,}?)(?=\d+\.|$)', all_text, re.DOTALL)
                for num, text in numbered_steps:
                    clean_text = text.strip().replace('\n', ' ').replace('  ', ' ')
                    if len(clean_text) > 10:
                        steps.append(f"{num}. {clean_text}")

        return steps

    def clean_step_content(self, step_element) -> str:
        """조리순서에서 광고/도구 추천 부분 제거"""
        # 광고/도구 추천 요소들 제거
        unwanted_selectors = [
            '.step_add',           # 도구 추천
            '.add_tool',           # 도구 광고
            '.add_tip',            # 팁 광고
            '.add_tip2',           # 팁 광고2
            'p.step_add',          # 단계 광고
            'a[href*="buyCpTools"]', # 도구 구매 링크
            '.recipe_ad',          # 레시피 광고
            '.shopping_link'       # 쇼핑 링크
        ]

        # 원본 요소 복사
        import copy
        cleaned_element = copy.deepcopy(step_element)

        # 불필요한 요소들 제거
        for selector in unwanted_selectors:
            for unwanted in cleaned_element.select(selector):
                unwanted.decompose()

        # 텍스트 추출 및 정리
        step_text = cleaned_element.get_text(separator=' ', strip=True)

        # 추가 필터링: 특정 패턴 제거
        import re
        # 도구 구매 관련 텍스트 제거
        step_text = re.sub(r'[가-힣]*\s*구매하기', '', step_text)
        step_text = re.sub(r'[가-힣]*\s*쇼핑몰', '', step_text)
        step_text = re.sub(r'광고|AD|ad', '', step_text)

        # 연속된 공백 정리
        step_text = re.sub(r'\s+', ' ', step_text)
        step_text = step_text.strip()

        return step_text

# Pinecone 업로드 시스템
class PineconeUploader:
    """Pinecone 업로드 전용 시스템"""

    def __init__(self, csv_file_path: str, index_name: str = "kadx-recipes"):  # 🔥 인덱스명 변경
        self.upstage_key, self.pinecone_key = setup_api_keys()
        self.csv_file_path = csv_file_path
        self.index_name = index_name

        # Pinecone 초기화
        self.pc = Pinecone(api_key=self.pinecone_key)

        # 임베딩 모델 초기화
        self.embeddings = UpstageEmbeddings(model="solar-embedding-1-large")

        # 파서와 크롤러 초기화
        self.kadx_parser = KADXParser(csv_file_path)
        self.steps_crawler = CookingStepsCrawler()

        # Pinecone 인덱스
        self.index = None
        self.vector_store = None

        print("🔧 Pinecone 업로드 시스템 초기화 완료!")

    def create_or_connect_index(self, force_new: bool = True):  # 🔥 기본값을 True로 변경
        """Pinecone 인덱스 생성 또는 연결"""
        try:
            existing_indexes = [index.name for index in self.pc.list_indexes()]

            if self.index_name in existing_indexes:
                if force_new:
                    print(f"🗑️ 기존 인덱스 '{self.index_name}' 삭제 중...")
                    self.pc.delete_index(self.index_name)
                    print(f"✅ 기존 인덱스 삭제 완료!")
                    time.sleep(10)  # 삭제 완료 대기
                else:
                    print(f"✅ 기존 인덱스 '{self.index_name}' 발견! 연결합니다.")
                    self.index = self.pc.Index(self.index_name)
                    stats = self.index.describe_index_stats()
                    vector_count = stats.total_vector_count
                    print(f"📊 기존 벡터 수: {vector_count}개")
                    return 'existing'

            print(f"🔨 새 인덱스 '{self.index_name}' 생성 중...")

            # 새 인덱스 생성
            self.pc.create_index(
                name=self.index_name,
                dimension=4096,  # Upstage Solar Embedding 차원
                metric='cosine',
                spec=ServerlessSpec(
                    cloud='aws',
                    region='us-east-1'
                )
            )

            # 인덱스 생성 대기
            print("⏳ 인덱스 생성 대기 중...")
            time.sleep(10)

            self.index = self.pc.Index(self.index_name)
            print(f"✅ 새 인덱스 '{self.index_name}' 생성 완료!")
            return 'new'

        except Exception as e:
            print(f"❌ 인덱스 생성/연결 실패: {e}")
            return 'failed'

    def process_recipes(self, recipe_limit: int = 20):
        """레시피 데이터 처리 (CSV + 조리순서 크롤링)"""
        print("🕷️ 레시피 데이터 처리 시작...")

        # 1. CSV 로드
        if not self.kadx_parser.load_csv():
            print("❌ CSV 파일 로드 실패")
            return []

        # 2. 레시피 데이터 추출 (CSV에서)
        recipe_data_list = self.kadx_parser.extract_recipe_data(limit=recipe_limit)

        if not recipe_data_list:
            print("❌ 추출된 레시피가 없습니다")
            return []

        # 3. 조리순서만 크롤링
        print(f"🕷️ {len(recipe_data_list)}개 레시피의 조리순서 크롤링 중...")
        enhanced_recipes = []
        success_count = 0
        fail_count = 0

        for i, recipe_data in enumerate(recipe_data_list):
            recipe_id = recipe_data['id']
            recipe_title = recipe_data['title']

            print(f"\n📋 진행률: {i+1}/{len(recipe_data_list)}")
            print(f"🆔 레시피 ID: {recipe_id}")
            print(f"📝 제목: {recipe_title}")

            # 조리순서만 크롤링
            steps_data = self.steps_crawler.get_cooking_steps(recipe_id)

            cooking_steps = steps_data.get('cooking_steps', [])

            if steps_data['success'] and cooking_steps:
                success_count += 1
                print(f"  ✅ 조리순서 크롤링 성공 ({len(cooking_steps)}단계)")
                for step in cooking_steps:
                    # 너무 긴 설명은 줄여서 출력
                    step_preview = step[:100] + "..." if len(step) > 100 else step
                    print(f"     {step_preview}")
            else:
                fail_count += 1
                print(f"  ❌ 조리순서 크롤링 실패: {steps_data.get('error', '조리순서를 찾을 수 없음')}")

            # CSV 데이터 + 크롤링된 조리순서로 완전한 레시피 생성
            formatted_content = self.format_recipe_content(recipe_data, cooking_steps)

            # 완성된 레시피 데이터
            enhanced_recipe = {
                'id': f"kadx_{recipe_id}",
                'content': formatted_content,
                'metadata': {
                    'title': recipe_title,
                    'category': recipe_data['category'],
                    'difficulty': recipe_data['difficulty'],
                    'time': recipe_data['time'],
                    'servings': recipe_data['servings'],
                    'cooking_method': recipe_data['cooking_method'],
                    'view_count': recipe_data.get('view_count', 0),
                    'image_url': recipe_data.get('image_url', ''),
                    'crawled': steps_data['success'],
                    'recipe_url': f"https://www.10000recipe.com/recipe/{recipe_id}",
                    'cooking_steps_count': len(cooking_steps)
                }
            }

            enhanced_recipes.append(enhanced_recipe)
            print(f"  📦 데이터 준비 완료")

        print(f"\n🎉 처리 완료! 조리순서 크롤링 성공: {success_count}개, 실패: {fail_count}개")
        return enhanced_recipes

    def format_recipe_content(self, recipe_data: Dict, cooking_steps: List[str]) -> str:
        """CSV 데이터 + 크롤링된 조리순서로 레시피 포맷팅"""

        content = f"""레시피: {recipe_data['title']}
카테고리: {recipe_data['category']}
난이도: {recipe_data['difficulty']}
소요시간: {recipe_data['time']}
인분: {recipe_data['servings']}
조리방법: {recipe_data['cooking_method']}

"""

        # CSV에서 가져온 설명
        if recipe_data.get('description'):
            content += f"설명: {recipe_data['description']}\n\n"

        # CSV에서 가져온 재료
        ingredients = recipe_data['ingredients']
        if ingredients:
            content += "재료:\n"
            for ingredient in ingredients:
                content += f"- {ingredient}\n"
            content += "\n"

        # 크롤링된 조리순서
        if cooking_steps:
            content += "조리과정:\n"
            for step in cooking_steps:
                content += f"{step}\n"
        else:
            content += "조리과정: 상세 조리법을 가져오지 못했습니다.\n"

        content += f"\n출처: https://www.10000recipe.com/recipe/{recipe_data['id']}"

        return content

    def clean_metadata_value(self, value):
        """메타데이터 값 정리"""
        if pd.isna(value) or value is None:
            return ""

        if isinstance(value, float) and pd.isna(value):
            return ""

        str_value = str(value)

        import re
        str_value = str_value.replace('\n', ' ').replace('\r', ' ')
        str_value = str_value.replace('\t', ' ').replace('\\', '')
        str_value = str_value.replace('"', "'")
        str_value = re.sub(r'\\u[0-9a-fA-F]{0,4}', '', str_value)
        str_value = re.sub(r'\s+', ' ', str_value)
        str_value = str_value.strip()

        if len(str_value) > 500:
            str_value = str_value[:500] + "..."

        return str_value

    def clean_recipe_metadata(self, metadata):
        """레시피 메타데이터 정리"""
        cleaned = {}

        cleaned['title'] = self.clean_metadata_value(metadata.get('title', ''))
        cleaned['category'] = self.clean_metadata_value(metadata.get('category', '기타'))
        cleaned['difficulty'] = self.clean_metadata_value(metadata.get('difficulty', '보통'))
        cleaned['cooking_method'] = self.clean_metadata_value(metadata.get('cooking_method', '기타'))

        # 시간 정보
        time_value = metadata.get('time', '')
        if pd.isna(time_value) or str(time_value).lower() in ['nan', 'none', '']:
            cleaned['time'] = "시간정보없음"
        else:
            cleaned['time'] = self.clean_metadata_value(time_value)

        # 인분 정보
        servings_value = metadata.get('servings', '')
        if pd.isna(servings_value) or str(servings_value).lower() in ['nan', 'none', '']:
            cleaned['servings'] = "인분정보없음"
        else:
            cleaned['servings'] = self.clean_metadata_value(servings_value)

        # 숫자형 데이터
        view_count = metadata.get('view_count', 0)
        if pd.isna(view_count) or not isinstance(view_count, (int, float)):
            cleaned['view_count'] = 0
        else:
            cleaned['view_count'] = int(view_count) if view_count >= 0 else 0

        # URL
        image_url = metadata.get('image_url', '')
        if pd.isna(image_url) or not str(image_url).startswith('http'):
            cleaned['image_url'] = ""
        else:
            cleaned['image_url'] = self.clean_metadata_value(image_url)

        cleaned['crawled'] = metadata.get('crawled', False)
        cleaned['recipe_url'] = self.clean_metadata_value(metadata.get('recipe_url', ''))
        cleaned['cooking_steps_count'] = metadata.get('cooking_steps_count', 0)

        return cleaned

    def upload_to_pinecone(self, enhanced_recipes: List[Dict]):
        """Pinecone에 업로드"""
        print("📚 Pinecone에 데이터 업로드 중...")

        if not enhanced_recipes:
            print("❌ 업로드할 레시피가 없습니다")
            return False

        try:
            # 텍스트 분할기 설정
            text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=4000,
                chunk_overlap=100,
                separators=["\n\n", "\n", ". ", " "]
            )

            # 문서 준비
            texts = []
            metadatas = []
            ids = []

            print(f"\n🔄 {len(enhanced_recipes)}개 레시피를 텍스트 청크로 분할 중...")

            for recipe in enhanced_recipes:
                recipe_id = recipe['id']
                recipe_title = recipe['metadata']['title']
                content = recipe["content"]
                crawled = recipe['metadata']['crawled']
                steps_count = recipe['metadata'].get('cooking_steps_count', 0)

                print(f"\n📄 처리 중: {recipe_title}")
                print(f"   🆔 ID: {recipe_id}")
                print(f"   🕷️ 조리순서 크롤링: {'성공' if crawled else '실패'}")
                if crawled:
                    print(f"   🍳 조리단계: {steps_count}단계")

                if pd.isna(content) or not content:
                    content = "내용이 없습니다."

                content = str(content)
                import re
                content = content.replace('\r\n', '\n').replace('\r', '\n')
                content = re.sub(r'\n{3,}', '\n\n', content)
                content = content.strip()

                # 텍스트 분할
                chunks = text_splitter.split_text(content)
                print(f"   📚 텍스트 청크: {len(chunks)}개")

                for i, chunk in enumerate(chunks):
                    if len(chunk.strip()) < 100:
                        continue

                    texts.append(chunk.strip())

                    # 메타데이터 정리
                    clean_metadata = self.clean_recipe_metadata(recipe["metadata"])
                    clean_metadata["chunk_id"] = i
                    clean_metadata["total_chunks"] = len(chunks)
                    metadatas.append(clean_metadata)

                    # 고유 ID 생성
                    chunk_id = f"{recipe_id}_chunk_{i}"
                    ids.append(chunk_id)

            print(f"\n📚 총 {len(texts)}개 텍스트 청크를 Pinecone에 업로드 중...")

            # 배치별로 업로드
            batch_size = 50
            total_batches = (len(texts) - 1) // batch_size + 1

            for i in range(0, len(texts), batch_size):
                batch_texts = texts[i:i+batch_size]
                batch_metadatas = metadatas[i:i+batch_size]
                batch_ids = ids[i:i+batch_size]

                current_batch = i//batch_size + 1

                print(f"\n📦 배치 {current_batch}/{total_batches}: {len(batch_texts)}개 청크 업로드 중...")

                # 배치의 레시피 정보 요약 출력
                batch_recipes = set()
                for metadata in batch_metadatas:
                    recipe_info = f"{metadata['title']}"
                    if metadata.get('crawled'):
                        recipe_info += f" (조리순서O)"
                    else:
                        recipe_info += f" (조리순서X)"
                    batch_recipes.add(recipe_info)

                print(f"   📋 포함된 레시피: {len(batch_recipes)}개")
                for recipe_info in list(batch_recipes)[:3]:  # 처음 3개만 출력
                    print(f"      - {recipe_info}")
                if len(batch_recipes) > 3:
                    print(f"      ... 외 {len(batch_recipes)-3}개")

                if i == 0:
                    # 첫 배치는 새로 생성
                    self.vector_store = PineconeVectorStore.from_texts(
                        texts=batch_texts,
                        embedding=self.embeddings,
                        metadatas=batch_metadatas,
                        ids=batch_ids,
                        index_name=self.index_name
                    )
                    print(f"   ✅ 새 벡터 스토어 생성 완료")
                else:
                    # 이후 배치는 추가
                    self.vector_store.add_texts(
                        texts=batch_texts,
                        metadatas=batch_metadatas,
                        ids=batch_ids
                    )
                    print(f"   ✅ 배치 {current_batch} 추가 완료")

                # 배치 간 딜레이
                time.sleep(1)

            print(f"\n🎉 업로드 완료!")
            print(f"📊 총 {len(texts)}개 텍스트 청크가 Pinecone에 업로드되었습니다!")

            # 성공한 크롤링 통계
            successful_crawls = sum(1 for recipe in enhanced_recipes if recipe['metadata']['crawled'])
            total_steps = sum(recipe['metadata'].get('cooking_steps_count', 0) for recipe in enhanced_recipes)

            print(f"📈 업로드 통계:")
            print(f"   - 총 레시피: {len(enhanced_recipes)}개")
            print(f"   - 조리순서 크롤링 성공: {successful_crawls}개")
            print(f"   - 총 조리단계: {total_steps}단계")
            print(f"   - 텍스트 청크: {len(texts)}개")

            return True

        except Exception as e:
            print(f"❌ Pinecone 업로드 중 오류: {e}")
            print(f"오류 상세: {type(e).__name__}: {str(e)}")
            return False

    def run_upload(self, recipe_limit: int = 20, force_new_index: bool = True):  # 🔥 기본값 True로 변경
        """전체 업로드 프로세스 실행"""
        print("🚀 CSV + 조리순서 크롤링 → Pinecone 업로드 프로세스 시작!")
        print("=" * 60)

        # 1. Pinecone 인덱스 생성/연결 (기존 데이터 삭제 후 새로 생성)
        index_status = self.create_or_connect_index(force_new=force_new_index)
        if index_status == 'failed':
            print("❌ 인덱스 설정 실패")
            return False

        # 2. 레시피 데이터 처리 (CSV + 조리순서 크롤링)
        enhanced_recipes = self.process_recipes(recipe_limit)
        if not enhanced_recipes:
            print("❌ 레시피 처리 실패")
            return False

        # 3. Pinecone에 업로드
        if not self.upload_to_pinecone(enhanced_recipes):
            print("❌ Pinecone 업로드 실패")
            return False

        print("=" * 60)
        print("🎉 업로드 완료!")
        print(f"📊 총 {len(enhanced_recipes)}개 레시피가 Pinecone에 업로드되었습니다!")
        print(f"🔗 인덱스명: {self.index_name}")

        return True

# 간단한 사용 함수
def upload_recipes_to_pinecone(csv_file_path: str, recipe_limit: int = 20,
                              index_name: str = "kadx-recipes",  # 🔥 인덱스명 변경
                              force_new_index: bool = True):     # 🔥 기본값 True로 변경
    """레시피를 Pinecone에 업로드하는 메인 함수"""

    uploader = PineconeUploader(csv_file_path, index_name)
    return uploader.run_upload(recipe_limit, force_new_index)

# 사용법 안내
print("""
🍳 CSV + 조리순서 크롤링 → Pinecone 업로드 시스템

🚀 사용법:
   csv_path = "/content/241226.csv"
   upload_recipes_to_pinecone(csv_path, recipe_limit=20)

📋 주요 변경사항:
   ✅ 인덱스명: 'kadx-recipes-crawled' → 'kadx-recipes'
   ✅ 기존 데이터 자동 삭제 후 새로 업로드 (force_new_index=True)
   ✅ 로컬 시스템과 동일한 인덱스명 사용

⚠️ 주의사항:
   - 기존 'kadx-recipes' 인덱스가 있으면 삭제 후 새로 생성
   - 조리순서 크롤링 시 1초 딜레이로 시간 소요
   - Pinecone free tier: 1개 인덱스, 100,000 벡터 제한
""")

# 실행 예제
if __name__ == "__main__":
    # 테스트 실행
    csv_path = "/content/241226.csv"

    # 5개 레시피로 테스트 (기존 데이터 삭제 후 새로 생성)
    print("🧪 1000개 레시피로 테스트 실행...")
    success = upload_recipes_to_pinecone(csv_path, recipe_limit=1000, force_new_index=True)

    if success:
        print("✅ 테스트 완료!")
        print("💡 이제 로컬에서 'python main.py' 실행하면 새 데이터를 사용합니다!")
    else:
        print("❌ 테스트 실패")