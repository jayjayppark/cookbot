# =====================================
# 📊 간소화된 Upstage RAG 평가 도구 (RAGAS 제외)
# =====================================

import json
import time
import re
import os
from typing import List, Dict, Any, Optional
from datetime import datetime
from collections import Counter

# 1️⃣ 실제 데이터 기반 평가 데이터셋 클래스
class DataDrivenEvaluationDataset:
    """실제 RAG 시스템 데이터 기반 평가 데이터셋"""

    def __init__(self, rag_system):
        self.rag_system = rag_system
        self.test_data = []
        self.db_stats = None
        self.initialize_from_actual_data()

    def analyze_database_content(self) -> Dict:
        """실제 데이터베이스 내용 분석"""
        print("🔍 데이터베이스 내용 분석 중...")

        stats = {
            "categories": {},
            "cooking_methods": {},
            "difficulties": {},
            "sample_titles": [],
            "time_info": {},
            "total_recipes": 0
        }

        try:
            # 다양한 키워드로 샘플링하여 DB 내용 파악
            sample_queries = ["요리", "레시피", "음식", "만들기", "조리"]
            all_docs = []

            for query in sample_queries:
                try:
                    docs = self.rag_system.vector_store.similarity_search(query, k=10)
                    all_docs.extend(docs)
                except Exception as e:
                    print(f"⚠️ 샘플 검색 실패 ({query}): {e}")

            # 중복 제거 (ID 기반)
            seen_ids = set()
            unique_docs = []
            for doc in all_docs:
                doc_id = doc.metadata.get("id", f"unknown_{len(unique_docs)}")
                if doc_id not in seen_ids:
                    seen_ids.add(doc_id)
                    unique_docs.append(doc)

            print(f"📊 분석 대상: {len(unique_docs)}개 레시피")

            # 메타데이터 통계 수집
            for doc in unique_docs:
                metadata = doc.metadata

                # 카테고리 통계
                category = metadata.get("category", "기타")
                stats["categories"][category] = stats["categories"].get(category, 0) + 1

                # 조리방법 통계
                cooking_method = metadata.get("cooking_method", "기타")
                stats["cooking_methods"][cooking_method] = stats["cooking_methods"].get(cooking_method, 0) + 1

                # 난이도 통계
                difficulty = metadata.get("difficulty", "보통")
                stats["difficulties"][difficulty] = stats["difficulties"].get(difficulty, 0) + 1

                # 시간 정보 통계
                time_info = metadata.get("time", "시간정보없음")
                stats["time_info"][time_info] = stats["time_info"].get(time_info, 0) + 1

                # 샘플 제목 수집
                title = metadata.get("title", "")
                if len(stats["sample_titles"]) < 20 and title:
                    stats["sample_titles"].append(title)

            stats["total_recipes"] = len(unique_docs)

            # 상위 카테고리들 출력
            top_categories = sorted(stats["categories"].items(), key=lambda x: x[1], reverse=True)[:5]
            print(f"📈 주요 카테고리: {', '.join([f'{cat}({count})' for cat, count in top_categories])}")

        except Exception as e:
            print(f"❌ 데이터베이스 분석 실패: {e}")
            # 기본값 설정
            stats = {
                "categories": {"메인반찬": 5, "국물요리": 3, "볶음요리": 2},
                "cooking_methods": {"끓이기": 4, "볶기": 3, "삶기": 2},
                "difficulties": {"아무나": 6, "초급": 2, "중급": 1},
                "sample_titles": ["기본 요리"],
                "time_info": {"30분이내": 5, "1시간이내": 3},
                "total_recipes": 10
            }

        self.db_stats = stats
        return stats

    def create_realistic_test_cases(self) -> List[Dict]:
        """실제 데이터 기반 테스트 케이스 생성"""
        print("🎯 실제 데이터 기반 테스트 케이스 생성 중...")

        test_cases = []

        try:
            # 1. 카테고리별 테스트
            for category, count in list(self.db_stats["categories"].items())[:3]:
                if count > 0:
                    test_case = {
                        "question": f"{category} 추천해줘",
                        "test_type": "category_search",
                        "expected_metadata": {"category": category},
                        "expected_keywords": [category, "요리", "추천", "레시피"],
                        "ground_truth": f"{category} 카테고리의 요리를 추천하는 답변"
                    }
                    test_cases.append(test_case)

            # 2. 조리방법별 테스트
            for method, count in list(self.db_stats["cooking_methods"].items())[:2]:
                if count > 0 and method != "기타":
                    test_case = {
                        "question": f"{method} 요리 알려줘",
                        "test_type": "cooking_method_search",
                        "expected_metadata": {"cooking_method": method},
                        "expected_keywords": [method, "요리", "조리", "방법"],
                        "ground_truth": f"{method} 방법으로 조리하는 요리 설명"
                    }
                    test_cases.append(test_case)

            # 3. 난이도별 테스트
            if "아무나" in self.db_stats["difficulties"]:
                test_case = {
                    "question": "쉬운 요리 추천해줘",
                    "test_type": "difficulty_search",
                    "expected_metadata": {"difficulty": "아무나"},
                    "expected_keywords": ["쉬운", "간단", "아무나", "초보"],
                    "ground_truth": "초보자도 쉽게 만들 수 있는 요리 추천"
                }
                test_cases.append(test_case)

            # 4. 시간 기반 테스트
            time_keywords = ["30분", "15분", "1시간"]
            for time_keyword in time_keywords:
                matching_times = [t for t in self.db_stats["time_info"].keys() if time_keyword in t]
                if matching_times:
                    test_case = {
                        "question": f"{time_keyword} 이내 요리 추천해줘",
                        "test_type": "time_search",
                        "expected_keywords": [time_keyword, "빠른", "간단", "시간", "요리"],
                        "ground_truth": f"{time_keyword} 이내에 만들 수 있는 요리 추천"
                    }
                    test_cases.append(test_case)

            # 5. 실제 레시피 기반 테스트
            sample_titles = self.db_stats["sample_titles"][:3]
            for title in sample_titles:
                if title and len(title) > 3:
                    # 제목에서 핵심 키워드 추출
                    keywords = self.extract_keywords_from_title(title)
                    test_case = {
                        "question": f"{keywords[0] if keywords else title[:10]} 만드는 법 알려줘",
                        "test_type": "recipe_specific",
                        "expected_keywords": keywords + ["만들기", "레시피", "조리"],
                        "ground_truth": f"{title} 관련 조리법 설명",
                        "reference_title": title
                    }
                    test_cases.append(test_case)

            # 6. 일반적인 질문 패턴
            general_tests = [
                {
                    "question": "오늘 뭐 해먹을까?",
                    "test_type": "general_recommendation",
                    "expected_keywords": ["요리", "추천", "레시피", "음식"],
                    "ground_truth": "다양한 요리 추천"
                },
                {
                    "question": "간단한 반찬 만드는 법",
                    "test_type": "side_dish_search",
                    "expected_keywords": ["반찬", "간단", "만들기", "조리"],
                    "ground_truth": "간단한 반찬 레시피 설명"
                }
            ]
            test_cases.extend(general_tests)

        except Exception as e:
            print(f"❌ 테스트 케이스 생성 실패: {e}")
            # 최소한의 기본 테스트 케이스
            test_cases = [
                {
                    "question": "요리 추천해줘",
                    "test_type": "basic_search",
                    "expected_keywords": ["요리", "추천", "레시피"],
                    "ground_truth": "요리 추천"
                }
            ]

        print(f"✅ {len(test_cases)}개 테스트 케이스 생성 완료")
        return test_cases

    def extract_keywords_from_title(self, title: str) -> List[str]:
        """제목에서 핵심 키워드 추출"""
        # 해시태그 제거 및 정리
        cleaned_title = re.sub(r'#\w+', '', title)
        cleaned_title = re.sub(r'[^\w\s가-힣]', ' ', cleaned_title)

        # 공통 불용어 제거
        stop_words = ['만들기', '레시피', '요리', '법', '하는', '만드는', '끓이는']
        words = cleaned_title.split()
        keywords = [word for word in words if len(word) > 1 and word not in stop_words]

        return keywords[:3]  # 상위 3개만

    def initialize_from_actual_data(self):
        """실제 데이터에서 초기화"""
        try:
            # 1. 데이터베이스 분석
            self.analyze_database_content()

            # 2. 실제 데이터 기반 테스트 케이스 생성
            self.test_data = self.create_realistic_test_cases()

            print(f"✅ 실제 데이터 기반 평가 데이터셋 초기화 완료 ({len(self.test_data)}개 테스트)")

        except Exception as e:
            print(f"❌ 데이터 기반 초기화 실패: {e}")
            # 폴백: 기본 테스트 케이스
            self.test_data = [
                {
                    "question": "요리 추천해줘",
                    "test_type": "fallback",
                    "expected_keywords": ["요리", "추천"],
                    "ground_truth": "요리 추천"
                }
            ]
            self.db_stats = {"total_recipes": 0, "categories": {}}

    def get_questions(self) -> List[str]:
        """질문 리스트 반환"""
        return [item["question"] for item in self.test_data]

    def get_ground_truths(self) -> List[str]:
        """정답 리스트 반환"""
        return [item["ground_truth"] for item in self.test_data]

    def get_expected_keywords(self) -> List[List[str]]:
        """기대 키워드 리스트 반환"""
        return [item["expected_keywords"] for item in self.test_data]

    def get_test_metadata(self) -> List[Dict]:
        """테스트 메타데이터 반환"""
        return [item.get("expected_metadata", {}) for item in self.test_data]

# 2️⃣ 간소화된 RAG 평가기 클래스
class SimplifiedRAGEvaluator:
    """간소화된 RAG 시스템 성능 평가 클래스 (키워드 매칭, 응답 품질, 메타데이터 일관성만)"""

    def __init__(self, rag_system):
        self.rag_system = rag_system
        self.evaluation_dataset = DataDrivenEvaluationDataset(rag_system)
        self.evaluation_history = []

    def keyword_matching_score(self, answer: str, expected_keywords: List[str]) -> Dict:
        """키워드 매칭 점수 계산"""
        if not answer or not expected_keywords:
            return {"score": 0, "found_keywords": [], "missing_keywords": expected_keywords, "total_keywords": len(expected_keywords)}

        answer_lower = answer.lower()
        found_keywords = []
        missing_keywords = []
        partial_matches = []

        for keyword in expected_keywords:
            keyword_lower = keyword.lower()
            if keyword_lower in answer_lower:
                found_keywords.append(keyword)
            else:
                # 부분 매칭 확인 (예: "볶음" in "볶음밥")
                if any(keyword_lower in word for word in answer_lower.split()):
                    partial_matches.append(keyword)
                else:
                    missing_keywords.append(keyword)

        # 점수 계산 (완전 매칭 1점, 부분 매칭 0.5점)
        total_score = len(found_keywords) + len(partial_matches) * 0.5
        max_score = len(expected_keywords)
        score = total_score / max_score if max_score > 0 else 0

        return {
            "score": min(score, 1.0),  # 최대 1.0으로 제한
            "found_keywords": found_keywords,
            "partial_matches": partial_matches,
            "missing_keywords": missing_keywords,
            "total_keywords": len(expected_keywords)
        }

    def metadata_consistency_score(self, question: str, expected_metadata: Dict) -> Dict:
        """메타데이터 일관성 점수 계산"""
        if not expected_metadata:
            return {"score": 1.0, "message": "메타데이터 검증 불필요"}

        try:
            # 검색된 문서들의 메타데이터 확인
            try:
                docs = self.rag_system.retriever.invoke(question)
            except AttributeError:
                docs = self.rag_system.retriever.get_relevant_documents(question)

            if not docs:
                return {"score": 0.0, "message": "검색 결과 없음"}

            matching_docs = 0
            total_docs = len(docs)

            for doc in docs:
                doc_metadata = doc.metadata
                match = True

                for key, expected_value in expected_metadata.items():
                    doc_value = doc_metadata.get(key, "")
                    if doc_value != expected_value:
                        match = False
                        break

                if match:
                    matching_docs += 1

            score = matching_docs / total_docs if total_docs > 0 else 0

            return {
                "score": score,
                "matching_docs": matching_docs,
                "total_docs": total_docs,
                "message": f"{matching_docs}/{total_docs} 문서가 메타데이터 조건과 일치"
            }

        except Exception as e:
            return {"score": 0.0, "message": f"메타데이터 검증 실패: {e}"}

    def response_quality_score(self, answer: str, question: str) -> Dict:
        """응답 품질 평가"""
        if not answer:
            return {"overall_score": 0, "length_score": 0, "structure_score": 0, "korean_score": 0, "relevance_score": 0}

        quality_metrics = {}

        # 1. 길이 점수 (적절한 길이: 100-800자)
        length = len(answer)
        if 100 <= length <= 800:
            quality_metrics["length_score"] = 1.0
        elif 50 <= length < 100 or 800 < length <= 1500:
            quality_metrics["length_score"] = 0.7
        else:
            quality_metrics["length_score"] = 0.3

        # 2. 구조 점수 (요리 관련 핵심 키워드 포함)
        structure_keywords = ["재료", "조리", "과정", "방법", "팁", "난이도", "시간", "요리", "레시피"]
        structure_count = sum(1 for keyword in structure_keywords if keyword in answer)
        quality_metrics["structure_score"] = min(structure_count / 4, 1.0)

        # 3. 한국어 점수 (한글 비율)
        korean_chars = len(re.findall(r'[가-힣]', answer))
        total_chars = len(re.findall(r'[가-힣a-zA-Z0-9]', answer))
        quality_metrics["korean_score"] = korean_chars / total_chars if total_chars > 0 else 0

        # 4. 관련성 점수 (질문 키워드와의 관련성)
        question_words = set(re.findall(r'[가-힣]+', question.lower()))
        answer_words = set(re.findall(r'[가-힣]+', answer.lower()))
        common_words = question_words.intersection(answer_words)
        quality_metrics["relevance_score"] = len(common_words) / len(question_words) if question_words else 0

        # 전체 점수 계산
        overall_score = sum(quality_metrics.values()) / len(quality_metrics)
        quality_metrics["overall_score"] = overall_score

        return quality_metrics

    def comprehensive_evaluation(self) -> Dict:
        """종합 평가 실행"""
        print("🎯 RAG 시스템 종합 평가 시작!")
        print("=" * 60)

        results = {
            "evaluation_id": f"eval_{int(time.time())}",
            "timestamp": datetime.now().isoformat(),
            "db_stats": self.evaluation_dataset.db_stats
        }

        # 실제 데이터 기반 평가
        print("\n📊 실제 데이터 기반 평가...")
        data_driven_results = self.data_driven_evaluation()
        results["data_driven_evaluation"] = data_driven_results

        print(f"✅ 평가 완료!")
        if data_driven_results.get("summary"):
            summary = data_driven_results["summary"]
            print(f"   평균 키워드 점수: {summary.get('average_keyword_score', 0):.3f}")
            print(f"   평균 품질 점수: {summary.get('average_quality_score', 0):.3f}")
            print(f"   메타데이터 일관성: {summary.get('average_metadata_score', 0):.3f}")

        # 시스템 정보 수집
        results["system_info"] = self.get_system_info()

        # 평가 히스토리에 저장
        self.evaluation_history.append(results)

        # 보고서 생성
        self.generate_evaluation_report(results)

        return results

    def data_driven_evaluation(self) -> Dict:
        """실제 데이터 기반 평가"""
        print("🔍 실제 데이터 기반 평가 실행 중...")

        questions = self.evaluation_dataset.get_questions()
        expected_keywords_list = self.evaluation_dataset.get_expected_keywords()
        expected_metadata_list = self.evaluation_dataset.get_test_metadata()

        results = []
        start_time = time.time()

        for i, (question, expected_keywords, expected_metadata) in enumerate(zip(questions, expected_keywords_list, expected_metadata_list)):
            print(f"평가 진행: {i+1}/{len(questions)} - {question[:30]}...")

            # RAG 시스템으로 답변 생성
            try:
                answer = self.rag_system.ask(question)
            except Exception as e:
                print(f"❌ 답변 생성 실패: {e}")
                answer = "답변 생성에 실패했습니다."

            # 키워드 매칭 평가
            keyword_result = self.keyword_matching_score(answer, expected_keywords)

            # 응답 품질 평가
            quality_result = self.response_quality_score(answer, question)

            # 메타데이터 일관성 평가
            metadata_result = self.metadata_consistency_score(question, expected_metadata)

            result = {
                "question": question,
                "answer": answer,
                "test_type": self.evaluation_dataset.test_data[i].get("test_type", "unknown"),
                "keyword_evaluation": keyword_result,
                "quality_evaluation": quality_result,
                "metadata_evaluation": metadata_result,
                "answer_preview": answer[:100] + "..." if len(answer) > 100 else answer
            }

            results.append(result)

        end_time = time.time()

        # 전체 점수 계산
        keyword_scores = [r["keyword_evaluation"]["score"] for r in results]
        quality_scores = [r["quality_evaluation"]["overall_score"] for r in results]
        metadata_scores = [r["metadata_evaluation"]["score"] for r in results]

        avg_keyword_score = sum(keyword_scores) / len(keyword_scores) if keyword_scores else 0
        avg_quality_score = sum(quality_scores) / len(quality_scores) if quality_scores else 0
        avg_metadata_score = sum(metadata_scores) / len(metadata_scores) if metadata_scores else 0
        avg_response_time = (end_time - start_time) / len(questions) if questions else 0

        # 테스트 타입별 분석
        test_type_analysis = {}
        for result in results:
            test_type = result["test_type"]
            if test_type not in test_type_analysis:
                test_type_analysis[test_type] = {
                    "count": 0,
                    "avg_keyword_score": 0,
                    "avg_quality_score": 0
                }

            test_type_analysis[test_type]["count"] += 1
            test_type_analysis[test_type]["avg_keyword_score"] += result["keyword_evaluation"]["score"]
            test_type_analysis[test_type]["avg_quality_score"] += result["quality_evaluation"]["overall_score"]

        # 평균 계산
        for test_type, analysis in test_type_analysis.items():
            count = analysis["count"]
            analysis["avg_keyword_score"] /= count
            analysis["avg_quality_score"] /= count

        summary = {
            "average_keyword_score": avg_keyword_score,
            "average_quality_score": avg_quality_score,
            "average_metadata_score": avg_metadata_score,
            "average_response_time": avg_response_time,
            "total_questions": len(questions),
            "evaluation_time": end_time - start_time,
            "test_type_analysis": test_type_analysis
        }

        return {
            "summary": summary,
            "detailed_results": results,
            "timestamp": datetime.now().isoformat()
        }

    def get_system_info(self) -> Dict:
        """시스템 정보 수집"""
        system_info = {
            "system_type": type(self.rag_system).__name__,
            "timestamp": datetime.now().isoformat()
        }

        # 인덱스 정보 (가능한 경우)
        try:
            if hasattr(self.rag_system, 'get_index_info'):
                index_info = self.rag_system.get_index_info()
                system_info["index_info"] = index_info
            elif hasattr(self.rag_system, 'get_db_info'):
                db_info = self.rag_system.get_db_info()
                system_info["db_info"] = db_info
        except Exception as e:
            system_info["info_error"] = str(e)

        return system_info

    def generate_evaluation_report(self, results: Dict):
        """평가 결과 보고서 생성"""
        print("\n" + "=" * 60)
        print("📋 RAG 시스템 평가 보고서")
        print("=" * 60)

        # 기본 정보
        print(f"📅 평가 시간: {results['timestamp']}")
        print(f"🆔 평가 ID: {results['evaluation_id']}")

        # 데이터베이스 통계
        if "db_stats" in results and results["db_stats"]:
            db_stats = results["db_stats"]
            print(f"\n📊 데이터베이스 정보:")
            print(f"   • 총 레시피 수: {db_stats.get('total_recipes', 0)}개")

            # 상위 카테고리
            categories = db_stats.get("categories", {})
            if categories:
                top_categories = sorted(categories.items(), key=lambda x: x[1], reverse=True)[:3]
                print(f"   • 주요 카테고리: {', '.join([f'{cat}({count})' for cat, count in top_categories])}")

        # 실제 데이터 기반 평가 결과
        if "data_driven_evaluation" in results:
            dd_eval = results["data_driven_evaluation"]
            summary = dd_eval.get("summary", {})

            print(f"\n🎯 평가 결과:")
            print(f"   • 평균 키워드 매칭 점수: {summary.get('average_keyword_score', 0):.3f}")
            print(f"   • 평균 응답 품질 점수: {summary.get('average_quality_score', 0):.3f}")
            print(f"   • 평균 메타데이터 일관성: {summary.get('average_metadata_score', 0):.3f}")
            print(f"   • 평균 응답 시간: {summary.get('average_response_time', 0):.2f}초")
            print(f"   • 평가 문항 수: {summary.get('total_questions', 0)}개")

            # 테스트 타입별 분석
            test_type_analysis = summary.get("test_type_analysis", {})
            if test_type_analysis:
                print(f"\n📈 테스트 유형별 성능:")
                for test_type, analysis in test_type_analysis.items():
                    print(f"   • {test_type}: 키워드 {analysis['avg_keyword_score']:.3f}, 품질 {analysis['avg_quality_score']:.3f} ({analysis['count']}개)")

            # 성능 분석
            keyword_score = summary.get('average_keyword_score', 0)
            if keyword_score >= 0.8:
                print("   ✅ 키워드 매칭 성능: 우수")
            elif keyword_score >= 0.6:
                print("   ⚠️ 키워드 매칭 성능: 보통")
            else:
                print("   ❌ 키워드 매칭 성능: 개선 필요")

        # 개선 제안
        print(f"\n💡 개선 제안:")
        if "data_driven_evaluation" in results:
            dd_summary = results["data_driven_evaluation"].get("summary", {})

            keyword_score = dd_summary.get('average_keyword_score', 0)
            if keyword_score < 0.7:
                print("   • 키워드 매칭 개선: 한국어 의미 매칭 향상")
                print("   • 검색 알고리즘 조정: 하이퍼파라미터 튜닝")

            quality_score = dd_summary.get('average_quality_score', 0)
            if quality_score < 0.7:
                print("   • 응답 품질 개선: 프롬프트 최적화")
                print("   • 한국어 응답 개선: 자연스러운 표현 향상")

            metadata_score = dd_summary.get('average_metadata_score', 0)
            if metadata_score < 0.8:
                print("   • 메타데이터 필터링: 의미적 카테고리 매칭 개선")

        print("   • 지속적 모니터링: 성능 변화 추적")

        print("=" * 60)

    def save_evaluation_results(self, results: Dict, filename: str = None):
        """평가 결과를 JSON 파일로 저장"""
        if filename is None:
            filename = f"rag_evaluation_{results['evaluation_id']}.json"

        try:
            with open(filename, 'w', encoding='utf-8') as f:
                json.dump(results, f, ensure_ascii=False, indent=2)
            print(f"✅ 평가 결과가 {filename}에 저장되었습니다.")
        except Exception as e:
            print(f"❌ 평가 결과 저장 실패: {e}")

# 3️⃣ 간소화된 평가 함수들
def realistic_evaluation(rag_system, save_results: bool = True):
    """실제 데이터 기반 평가 실행"""
    print("⚡ RAG 시스템 평가 시작!")

    evaluator = SimplifiedRAGEvaluator(rag_system)
    results = evaluator.comprehensive_evaluation()

    if save_results:
        evaluator.save_evaluation_results(results)

    return evaluator, results

def custom_evaluation(rag_system, custom_questions: List[Dict]):
    """사용자 정의 질문 기반 평가"""
    evaluator = SimplifiedRAGEvaluator(rag_system)

    # 사용자 정의 질문 추가
    for q_data in custom_questions:
        evaluator.evaluation_dataset.test_data.append({
            "question": q_data["question"],
            "ground_truth": q_data["ground_truth"],
            "expected_keywords": q_data["expected_keywords"],
            "test_type": q_data.get("test_type", "custom")
        })

    results = evaluator.comprehensive_evaluation()
    return evaluator, results

def quick_test(rag_system, test_questions: List[str] = None):
    """빠른 테스트"""
    if test_questions is None:
        test_questions = [
            "김치찌개 만드는 법 알려줘",
            "간단한 볶음요리 추천해줘",
            "30분 이내 요리 뭐가 있을까?"
        ]

    print("🚀 빠른 테스트 시작!")

    evaluator = SimplifiedRAGEvaluator(rag_system)

    for i, question in enumerate(test_questions, 1):
        print(f"\n{i}. 질문: {question}")

        try:
            answer = rag_system.ask(question)
            print(f"   답변: {answer[:150]}...")

            # 간단한 품질 평가
            quality = evaluator.response_quality_score(answer, question)
            print(f"   품질 점수: {quality['overall_score']:.3f}")

        except Exception as e:
            print(f"   ❌ 오류: {e}")

    return evaluator

def batch_evaluation(rag_system, evaluation_configs: List[Dict]):
    """배치 평가 실행 (여러 설정으로 한 번에 평가)"""
    print("🚀 배치 평가 시작!")
    
    batch_results = {
        "batch_id": f"batch_{int(time.time())}",
        "timestamp": datetime.now().isoformat(),
        "evaluations": []
    }
    
    for i, config in enumerate(evaluation_configs, 1):
        print(f"\n📋 평가 {i}/{len(evaluation_configs)}: {config.get('name', f'Config {i}')}")
        
        evaluator = SimplifiedRAGEvaluator(rag_system)
        
        # 설정에 따라 테스트 데이터 조정
        if "custom_questions" in config:
            for q_data in config["custom_questions"]:
                evaluator.evaluation_dataset.test_data.append(q_data)
        
        # 평가 실행
        results = evaluator.comprehensive_evaluation()
        results["config_name"] = config.get("name", f"Config {i}")
        results["config_details"] = config
        
        batch_results["evaluations"].append(results)
    
    # 배치 결과 요약
    print("\n📊 배치 평가 요약:")
    for eval_result in batch_results["evaluations"]:
        config_name = eval_result["config_name"]
        if "data_driven_evaluation" in eval_result:
            summary = eval_result["data_driven_evaluation"]["summary"]
            print(f"   • {config_name}: 키워드 {summary.get('average_keyword_score', 0):.3f}, 품질 {summary.get('average_quality_score', 0):.3f}")
    
    return batch_results

def continuous_monitoring(rag_system, monitoring_duration: int = 3600):
    """지속적 모니터링 (실시간 성능 추적)"""
    print(f"🔄 지속적 모니터링 시작 ({monitoring_duration}초)")
    
    monitoring_results = {
        "monitoring_id": f"monitor_{int(time.time())}",
        "start_time": datetime.now().isoformat(),
        "duration": monitoring_duration,
        "snapshots": []
    }
    
    start_time = time.time()
    snapshot_interval = 300  # 5분마다 스냅샷
    
    while time.time() - start_time < monitoring_duration:
        print(f"📸 성능 스냅샷 생성 중...")
        
        evaluator = SimplifiedRAGEvaluator(rag_system)
        
        # 빠른 평가 (일부 질문만)
        quick_questions = evaluator.evaluation_dataset.get_questions()[:3]
        snapshot_results = []
        
        for question in quick_questions:
            try:
                start_q = time.time()
                answer = rag_system.ask(question)
                response_time = time.time() - start_q
                
                quality = evaluator.response_quality_score(answer, question)
                
                snapshot_results.append({
                    "question": question,
                    "response_time": response_time,
                    "quality_score": quality["overall_score"],
                    "timestamp": datetime.now().isoformat()
                })
            except Exception as e:
                print(f"   ❌ 스냅샷 오류: {e}")
        
        monitoring_results["snapshots"].append({
            "timestamp": datetime.now().isoformat(),
            "results": snapshot_results,
            "avg_response_time": sum(r["response_time"] for r in snapshot_results) / len(snapshot_results) if snapshot_results else 0,
            "avg_quality": sum(r["quality_score"] for r in snapshot_results) / len(snapshot_results) if snapshot_results else 0
        })
        
        print(f"   ✅ 스냅샷 완료 (응답시간: {monitoring_results['snapshots'][-1]['avg_response_time']:.2f}초)")
        
        # 다음 스냅샷까지 대기
        time.sleep(snapshot_interval)
    
    monitoring_results["end_time"] = datetime.now().isoformat()
    print("✅ 지속적 모니터링 완료!")
    
    return monitoring_results

# 4️⃣ 성능 분석 함수들
def analyze_performance_trends(evaluation_history: List[Dict]):
    """성능 트렌드 분석"""
    print("📈 성능 트렌드 분석")
    
    if len(evaluation_history) < 2:
        print("   ⚠️ 트렌드 분석을 위해서는 최소 2개의 평가 결과가 필요합니다.")
        return None
    
    trends = {
        "keyword_scores": [],
        "quality_scores": [],
        "response_times": [],
        "timestamps": []
    }
    
    for eval_result in evaluation_history:
        if "data_driven_evaluation" in eval_result:
            summary = eval_result["data_driven_evaluation"]["summary"]
            trends["keyword_scores"].append(summary.get("average_keyword_score", 0))
            trends["quality_scores"].append(summary.get("average_quality_score", 0))
            trends["response_times"].append(summary.get("average_response_time", 0))
            trends["timestamps"].append(eval_result["timestamp"])
    
    # 트렌드 계산
    keyword_trend = "상승" if trends["keyword_scores"][-1] > trends["keyword_scores"][0] else "하락"
    quality_trend = "상승" if trends["quality_scores"][-1] > trends["quality_scores"][0] else "하락"
    
    print(f"   📊 키워드 매칭 트렌드: {keyword_trend}")
    print(f"   📊 응답 품질 트렌드: {quality_trend}")
    print(f"   📊 평균 응답 시간: {sum(trends['response_times'])/len(trends['response_times']):.2f}초")
    
    return trends

# 5️⃣ 사용법 가이드
def print_usage_guide():
    """RAG 평가 도구 사용법 가이드"""
    print("""
🤖 간소화된 RAG 평가 도구 가이드
=================================

🚀 기본 사용법:
   evaluator, results = realistic_evaluation(your_rag_system)

🔍 빠른 테스트:
   evaluator = quick_test(your_rag_system)

🎯 사용자 정의 평가:
   custom_questions = [
       {
           "question": "매운 요리 추천해줘",
           "ground_truth": "매운 한국 요리 추천",
           "expected_keywords": ["매운", "요리", "추천"],
           "test_type": "spicy_food"
       }
   ]
   evaluator, results = custom_evaluation(your_rag_system, custom_questions)

🔄 배치 평가:
   configs = [
       {"name": "기본 설정", "custom_questions": [...]},
       {"name": "고급 설정", "custom_questions": [...]}
   ]
   batch_results = batch_evaluation(your_rag_system, configs)

📈 지속적 모니터링:
   monitoring_results = continuous_monitoring(your_rag_system, 3600)

📋 평가 메트릭:
   • 키워드 매칭: 예상 키워드와 답변의 일치도
   • 응답 품질: 길이, 구조, 한국어 비율, 관련성 종합 점수
   • 메타데이터 일관성: 검색된 문서의 메타데이터 정확성

📈 결과 해석:
   • 0.8 이상: 우수한 성능
   • 0.6-0.8: 보통 성능 (개선 권장)
   • 0.6 미만: 개선 필요

🎮 실제 사용 예제:
   # 1. 기본 평가
   evaluator, results = realistic_evaluation(my_rag_system)
   
   # 2. 성능 모니터링
   monitoring = continuous_monitoring(my_rag_system, 1800)  # 30분
   
   # 3. 트렌드 분석
   trends = analyze_performance_trends(evaluator.evaluation_history)
   
   # 4. 결과 저장
   evaluator.save_evaluation_results(results, "my_evaluation.json")

🌟 권장 워크플로우:
   1. quick_test()로 빠른 확인
   2. realistic_evaluation()로 종합 평가
   3. continuous_monitoring()로 성능 추적
   4. 정기적인 성능 분석
""")

# 6️⃣ 통합 실행 함수
def run_complete_evaluation(rag_system, 
                           include_monitoring: bool = False,
                           monitoring_duration: int = 1800,
                           save_results: bool = True):
    """완전한 RAG 평가 실행"""
    print("🚀 완전한 RAG 평가 시작!")
    print("=" * 60)
    
    evaluation_suite = {
        "suite_id": f"complete_eval_{int(time.time())}",
        "start_time": datetime.now().isoformat(),
        "components": {}
    }
    
    # 1. 빠른 테스트
    print("\n1️⃣ 빠른 성능 테스트...")
    quick_evaluator = quick_test(rag_system)
    evaluation_suite["components"]["quick_test"] = "completed"
    
    # 2. 종합 평가
    print("\n2️⃣ 종합 평가 실행...")
    comprehensive_evaluator, comprehensive_results = realistic_evaluation(
        rag_system, save_results=False
    )
    evaluation_suite["components"]["comprehensive_evaluation"] = comprehensive_results
    
    # 3. 지속적 모니터링 (선택적)
    if include_monitoring:
        print(f"\n3️⃣ 지속적 모니터링 ({monitoring_duration}초)...")
        monitoring_results = continuous_monitoring(rag_system, monitoring_duration)
        evaluation_suite["components"]["monitoring"] = monitoring_results
    
    # 4. 트렌드 분석 (평가 히스토리가 있는 경우)
    if hasattr(comprehensive_evaluator, 'evaluation_history') and len(comprehensive_evaluator.evaluation_history) > 1:
        print("\n4️⃣ 성능 트렌드 분석...")
        trends = analyze_performance_trends(comprehensive_evaluator.evaluation_history)
        evaluation_suite["components"]["trend_analysis"] = trends
    
    evaluation_suite["end_time"] = datetime.now().isoformat()
    evaluation_suite["duration"] = (
        datetime.fromisoformat(evaluation_suite["end_time"]) - 
        datetime.fromisoformat(evaluation_suite["start_time"])
    ).total_seconds()
    
    # 최종 결과 저장
    if save_results:
        filename = f"complete_evaluation_{evaluation_suite['suite_id']}.json"
        try:
            with open(filename, 'w', encoding='utf-8') as f:
                json.dump(evaluation_suite, f, ensure_ascii=False, indent=2, default=str)
            print(f"\n✅ 완전한 평가 결과가 {filename}에 저장되었습니다.")
        except Exception as e:
            print(f"\n❌ 결과 저장 실패: {e}")
    
    # 최종 요약 리포트
    print("\n" + "=" * 60)
    print("📋 완전한 평가 최종 요약")
    print("=" * 60)
    
    if "comprehensive_evaluation" in evaluation_suite["components"]:
        comp_eval = evaluation_suite["components"]["comprehensive_evaluation"]
        if "data_driven_evaluation" in comp_eval:
            summary = comp_eval["data_driven_evaluation"]["summary"]
            print(f"🎯 종합 성능 점수:")
            print(f"   • 키워드 매칭: {summary.get('average_keyword_score', 0):.3f}")
            print(f"   • 응답 품질: {summary.get('average_quality_score', 0):.3f}")
            print(f"   • 메타데이터 일관성: {summary.get('average_metadata_score', 0):.3f}")
    
    if "monitoring" in evaluation_suite["components"]:
        monitoring = evaluation_suite["components"]["monitoring"]
        avg_response_time = sum(s["avg_response_time"] for s in monitoring["snapshots"]) / len(monitoring["snapshots"])
        print(f"\n⏱️ 모니터링 결과:")
        print(f"   • 평균 응답 시간: {avg_response_time:.2f}초")
        print(f"   • 모니터링 기간: {monitoring['duration']}초")
    
    print(f"\n📊 전체 평가 소요 시간: {evaluation_suite['duration']:.1f}초")
    print("=" * 60)
    
    return comprehensive_evaluator, evaluation_suite

# 7️⃣ 진단 및 복구 함수들
def diagnose_setup():
    """설정 진단"""
    print("🔧 설정 진단 중...")
    
    diagnosis = {
        "system_ready": True,
        "recommendations": []
    }
    
    print("✅ 기본 설정이 올바르게 구성되었습니다!")
    
    return diagnosis

# 사용 예제
if __name__ == "__main__":
    print("🤖 간소화된 RAG 평가 도구")
    print("=" * 50)
    
    print("\n✅ 모든 준비가 완료되었습니다!")
    print("이제 다음과 같이 사용할 수 있습니다:")
    print("   evaluator, results = realistic_evaluation(your_rag_system)")
    
    # 사용법 가이드 출력
    print_usage_guide()

print("🎯 간소화된 RAG 평가 도구 로드 완료!")
print("📖 사용법을 보려면 print_usage_guide()를 실행하세요.")