"""
完整测试：白鹿原文档的 Hybrid Search vs 单独 Search 对比

流程：
1. 处理白鹿原.txt，存入向量库（FAISS）和图谱（Neo4j）
2. 准备测试问题
3. 对比三种检索方式：
   - 纯向量检索
   - 向量 + BM25
   - 向量 + BM25 + 图谱增强（Hybrid）
4. 用 LLM 评估答案质量
"""

import asyncio
import os
import sys
import time
import json
import logging
from typing import List, Dict

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Test questions about 白鹿原
TEST_QUESTIONS = [
    "白嘉轩有几个儿子？分别叫什么名字？",
    "黑娃的真名是什么？他的父亲是谁？",
    "田小娥和谁有关系？她的命运如何？",
    "白鹿原上谁是最有学问的人？",
    "鹿子霖和白嘉轩是什么关系？",
    "白孝文后来怎么样了？",
    "朱先生在白鹿原上的地位如何？",
    "白鹿原的故事发生在什么地方？",
]


async def load_document(file_path: str) -> str:
    """加载文档，尝试不同编码"""
    for encoding in ['gbk', 'utf-8', 'gb2312']:
        try:
            with open(file_path, 'r', encoding=encoding) as f:
                return f.read()
        except UnicodeDecodeError:
            continue
    raise ValueError(f"无法解码文件: {file_path}")


async def build_vector_store(text: str, tenant_id: str) -> dict:
    """构建向量存储"""
    import tempfile
    import shutil
    from core_logic import handle_document_processing_pipeline

    # 创建临时文件
    tmp_dir = tempfile.mkdtemp()
    tmp_file = os.path.join(tmp_dir, "白鹿原.txt")

    try:
        with open(tmp_file, 'w', encoding='utf-8') as f:
            f.write(text)

        # 配置向量化参数
        vectorizer_config = {
            "model_type": "azure_openai",
            "api_key": os.getenv("AZURE_OPENAI_API_KEY"),
            "api_base": os.getenv("AZURE_OPENAI_ENDPOINT"),
            "api_version": os.getenv("AZURE_OPENAI_API_VERSION", "2024-02-01"),
            "embedding_model": os.getenv("EMBEDDING_MODEL", "text-embedding-3-small"),
        }

        result = handle_document_processing_pipeline(
            tenant_id=tenant_id,
            uploaded_file_paths_list=[tmp_file],
            chunk_sizes_list=[2000],  # 2000 字符的 chunk
            vectorizer_config=vectorizer_config,
            build_bm25_flag=True,
        )
        return result
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


async def build_knowledge_graph(text: str, source: str) -> dict:
    """构建知识图谱"""
    from graph_builder import GraphBuilder

    builder = GraphBuilder(
        neo4j_uri=os.getenv("NEO4J_URI", "bolt://localhost:7687"),
        neo4j_user=os.getenv("NEO4J_USER", "neo4j"),
        neo4j_password=os.getenv("NEO4J_PASSWORD", "password"),
        chunk_size=4000,
    )

    try:
        result = await builder.build_from_text(text, source=source)
        return {
            "entities": result.unique_entities,
            "relations": result.unique_relations,
            "chunks": result.chunks_processed,
            "duration": result.duration_seconds,
        }
    finally:
        builder.close()


async def query_vector_only(tenant_id: str, question: str) -> dict:
    """纯向量检索"""
    from core_logic import handle_query_pipeline

    vectorizer_config = {
        "model_type": "azure_openai",
        "api_key": os.getenv("AZURE_OPENAI_API_KEY"),
        "api_base": os.getenv("AZURE_OPENAI_ENDPOINT"),
        "api_version": os.getenv("AZURE_OPENAI_API_VERSION", "2024-02-01"),
        "embedding_model": os.getenv("EMBEDDING_MODEL", "text-embedding-3-small"),
    }

    return handle_query_pipeline(
        tenant_id=tenant_id,
        user_query_text=question,
        vectorizer_config=vectorizer_config,
        use_bm25_flag=False,
        use_graph=False,
    )


async def query_vector_bm25(tenant_id: str, question: str) -> dict:
    """向量 + BM25 检索"""
    from core_logic import handle_query_pipeline

    vectorizer_config = {
        "model_type": "azure_openai",
        "api_key": os.getenv("AZURE_OPENAI_API_KEY"),
        "api_base": os.getenv("AZURE_OPENAI_ENDPOINT"),
        "api_version": os.getenv("AZURE_OPENAI_API_VERSION", "2024-02-01"),
        "embedding_model": os.getenv("EMBEDDING_MODEL", "text-embedding-3-small"),
    }

    return handle_query_pipeline(
        tenant_id=tenant_id,
        user_query_text=question,
        vectorizer_config=vectorizer_config,
        use_bm25_flag=True,
        use_graph=False,
    )


async def query_hybrid(tenant_id: str, question: str) -> dict:
    """Hybrid: 向量 + BM25 + 图谱增强"""
    from core_logic import handle_query_pipeline

    vectorizer_config = {
        "model_type": "azure_openai",
        "api_key": os.getenv("AZURE_OPENAI_API_KEY"),
        "api_base": os.getenv("AZURE_OPENAI_ENDPOINT"),
        "api_version": os.getenv("AZURE_OPENAI_API_VERSION", "2024-02-01"),
        "embedding_model": os.getenv("EMBEDDING_MODEL", "text-embedding-3-small"),
    }

    return handle_query_pipeline(
        tenant_id=tenant_id,
        user_query_text=question,
        vectorizer_config=vectorizer_config,
        use_bm25_flag=True,
        use_graph=True,
    )


async def evaluate_answer(question: str, answer: str, method: str) -> dict:
    """用 LLM 评估答案质量 (1-5分)"""
    from azure_client import chat_completion

    prompt = f"""请评估以下问答的质量，给出1-5分的评分。

问题：{question}
答案：{answer}

评分标准：
1分 - 完全错误或无关
2分 - 部分相关但大部分错误
3分 - 基本正确但不完整
4分 - 正确且较完整
5分 - 非常准确和完整

请只返回一个JSON：{{"score": 分数, "reason": "简短理由"}}"""

    try:
        response = chat_completion(
            messages=[{"role": "user", "content": prompt}],
            max_tokens=200,
        )
        # 解析 JSON
        result = json.loads(response)
        return {"score": result.get("score", 0), "reason": result.get("reason", "")}
    except Exception as e:
        logger.warning(f"评估失败: {e}")
        return {"score": 0, "reason": str(e)}


async def run_comparison_test():
    """运行完整的对比测试"""
    print("=" * 60)
    print("白鹿原 Hybrid Search 对比测试")
    print("=" * 60)

    tenant_id = os.getenv("TEST_TENANT_ID", "test_bailuyuan")
    doc_path = os.getenv("TEST_DOC_PATH", "./sample_doc.txt")

    # 1. 加载文档
    print("\n[1/4] 加载文档...")
    text = await load_document(doc_path)
    print(f"文档大小: {len(text):,} 字符")

    # 2. 构建向量存储
    print("\n[2/4] 构建向量存储（FAISS + BM25）...")
    start = time.time()
    vector_result = await build_vector_store(text, tenant_id)
    vector_time = time.time() - start
    print(f"向量存储构建完成: {vector_time:.1f}s")
    print(f"  - 状态: {vector_result.get('status')}")
    print(f"  - 文档数: {vector_result.get('total_documents', 'N/A')}")

    # 3. 构建知识图谱
    print("\n[3/4] 构建知识图谱（Neo4j）...")
    start = time.time()
    graph_result = await build_knowledge_graph(text, f"{tenant_id}:白鹿原.txt")
    graph_time = time.time() - start
    print(f"图谱构建完成: {graph_time:.1f}s")
    print(f"  - 实体数: {graph_result['entities']}")
    print(f"  - 关系数: {graph_result['relations']}")
    print(f"  - 处理块数: {graph_result['chunks']}")

    # 4. 运行对比测试
    print("\n[4/4] 运行检索对比测试...")
    print("-" * 60)

    results = {
        "vector_only": {"scores": [], "times": []},
        "vector_bm25": {"scores": [], "times": []},
        "hybrid": {"scores": [], "times": []},
    }

    for i, question in enumerate(TEST_QUESTIONS):
        print(f"\n问题 {i+1}/{len(TEST_QUESTIONS)}: {question}")

        # 纯向量
        start = time.time()
        r1 = await query_vector_only(tenant_id, question)
        t1 = time.time() - start
        answer1 = r1.get("answer", "无答案")

        # 向量+BM25
        start = time.time()
        r2 = await query_vector_bm25(tenant_id, question)
        t2 = time.time() - start
        answer2 = r2.get("answer", "无答案")

        # Hybrid
        start = time.time()
        r3 = await query_hybrid(tenant_id, question)
        t3 = time.time() - start
        answer3 = r3.get("answer", "无答案")
        has_graph = r3.get("graph_enhanced", False)

        # 评估
        eval1 = await evaluate_answer(question, answer1, "vector")
        eval2 = await evaluate_answer(question, answer2, "vector+bm25")
        eval3 = await evaluate_answer(question, answer3, "hybrid")

        results["vector_only"]["scores"].append(eval1["score"])
        results["vector_only"]["times"].append(t1)
        results["vector_bm25"]["scores"].append(eval2["score"])
        results["vector_bm25"]["times"].append(t2)
        results["hybrid"]["scores"].append(eval3["score"])
        results["hybrid"]["times"].append(t3)

        print(f"  [向量] {eval1['score']}分 ({t1:.2f}s): {answer1[:50]}...")
        print(f"  [向量+BM25] {eval2['score']}分 ({t2:.2f}s): {answer2[:50]}...")
        print(f"  [Hybrid] {eval3['score']}分 ({t3:.2f}s) [图谱:{has_graph}]: {answer3[:50]}...")

    # 汇总结果
    print("\n" + "=" * 60)
    print("测试结果汇总")
    print("=" * 60)

    for method, data in results.items():
        avg_score = sum(data["scores"]) / len(data["scores"]) if data["scores"] else 0
        avg_time = sum(data["times"]) / len(data["times"]) if data["times"] else 0
        print(f"\n{method}:")
        print(f"  平均得分: {avg_score:.2f}/5")
        print(f"  平均耗时: {avg_time:.2f}s")
        print(f"  各题得分: {data['scores']}")

    # 计算提升
    v_avg = sum(results["vector_only"]["scores"]) / len(results["vector_only"]["scores"])
    h_avg = sum(results["hybrid"]["scores"]) / len(results["hybrid"]["scores"])
    improvement = ((h_avg - v_avg) / v_avg * 100) if v_avg > 0 else 0

    print(f"\n{'='*60}")
    print(f"Hybrid vs 纯向量 提升: {improvement:+.1f}%")
    print(f"{'='*60}")

    return results


if __name__ == "__main__":
    asyncio.run(run_comparison_test())
