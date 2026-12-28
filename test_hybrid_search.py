"""
完整测试：白鹿原文档的 Hybrid Search vs 单独 Search 对比

流程：
1. 处理白鹿原.txt，存入向量库（Qdrant）和图谱（Neo4j）
2. 准备测试问题
3. 对比三种检索方式：
   - 文档向量 + Q2Q检索
   - 向量 + BM25
   - 向量 + BM25 + 图谱增强（Hybrid）
4. 用 LLM 评估答案质量
"""

import asyncio
import os
import time
import json
import logging

from rag_eval import MODES, query_mode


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
    from model_config import embedding_params
    from core_logic import handle_document_processing_pipeline

    # 创建临时文件
    tmp_dir = tempfile.mkdtemp()
    tmp_file = os.path.join(tmp_dir, "白鹿原.txt")

    try:
        with open(tmp_file, 'w', encoding='utf-8') as f:
            f.write(text)

        # 配置向量化参数
        vectorizer_config = embedding_params()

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
        neo4j_password=os.getenv("NEO4J_PASSWORD", ""),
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
            response_format={"type": "json_object"},
        )
        # 解析 JSON
        result = json.loads(response)
        score = result.get("score")
        if type(score) not in (int, float) or not 1 <= score <= 5:
            raise ValueError("Expected a score between 1 and 5")
        return {"score": score, "reason": result.get("reason", "")}
    except Exception as exc:
        logger.warning("Evaluation failed (%s)", type(exc).__name__)
        return {"score": None, "reason": "judge_failure"}


def summarize(scores, times, query_failures):
    valid = [s for s in scores if s is not None]
    judged = len(scores) - query_failures
    return {
        "samples": len(scores), "scored": len(valid),
        "mean_score": round(sum(valid) / len(valid), 3) if valid else None,
        "query_failures": query_failures, "judge_failures": judged - len(valid),
        "judge_failure_rate": round(1 - len(valid) / judged, 4) if judged else None,
        "mean_latency_s": round(sum(times) / len(times), 3) if times else None,
    }


def paired_change(baseline, trial):
    pairs = [(a, b) for a, b in zip(baseline, trial) if a is not None and b is not None]
    return {
        "pairs": len(pairs),
        "change_percent": round(100 * sum(b - a for a, b in pairs) / sum(a for a, _ in pairs), 2)
        if pairs else None,
    }


async def run_comparison_test():
    """运行完整的对比测试"""
    print("=" * 60)
    print("白鹿原 Hybrid Search 对比测试")
    print("=" * 60)

    from dotenv import load_dotenv
    load_dotenv()
    tenant_id = os.getenv("TEST_TENANT_ID", "test_bailuyuan")
    doc_path = os.getenv("TEST_DOC_PATH", "./sample_doc.txt")

    # 1. 加载文档
    print("\n[1/4] 加载文档...")
    text = await load_document(doc_path)
    print(f"文档大小: {len(text):,} 字符")

    # 2. 构建向量存储
    print("\n[2/4] 构建向量存储（Qdrant + BM25）...")
    start = time.time()
    vector_result = await build_vector_store(text, tenant_id)
    if vector_result.get("error"):
        raise RuntimeError("Vector indexing failed. Comparison cancelled.")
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

    results = {mode: {"scores": [], "times": [], "query_failures": 0} for mode in MODES}
    for i, question in enumerate(TEST_QUESTIONS, 1):
        for mode, data in results.items():
            start = time.perf_counter()
            try:
                response = query_mode(tenant_id, question, mode)
            except Exception as exc:
                logger.warning("Query failed (%s)", type(exc).__name__)
                response = {}
            answer = response.get("answer")
            if not answer or response.get("error"):
                data["query_failures"] += 1
                score = None
            else:
                data["times"].append(time.perf_counter() - start)
                score = (await evaluate_answer(question, answer, mode))["score"]
            data["scores"].append(score)
            print(f"{i}/{len(TEST_QUESTIONS)} {mode} {score if score is not None else '未计分'}")

    for mode, data in results.items():
        print(mode, json.dumps(summarize(**data), ensure_ascii=False))
    print("hybrid vs vector_only", paired_change(results["vector_only"]["scores"], results["hybrid"]["scores"]))
    return results


if __name__ == "__main__":
    asyncio.run(run_comparison_test())
