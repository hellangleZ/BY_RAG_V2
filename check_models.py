"""Server-only model diagnostics. No network calls unless --probe is explicit."""

import argparse
import json
import time

from model_config import embedding_info, embedding_params, llm_config, model_profile


def inspect_models(probe=False):
    config = llm_config()
    embedding = embedding_info()
    result = {
        "profile": model_profile(), "generation": config.public_info(), "embedding": embedding,
        "configured": config.configured and embedding["configured"], "checks": {},
    }
    if not probe or not result["configured"]:
        return result
    import azure_client
    import vectorizer

    def check(label, action):
        started = time.perf_counter()
        try:
            record = {"ok": True, **action()}
        except Exception as exc:
            record = {"ok": False, "error": type(exc).__name__}
        record["ms"] = round(1000 * (time.perf_counter() - started), 1)
        result["checks"][label] = record

    def text():
        completion = azure_client.chat_completion([{"role": "user", "content": "Reply OK."}], max_tokens=64)
        if not completion.strip():
            raise ValueError("Empty completion")
        return {}

    def stream():
        content = "".join(azure_client.chat_completion_stream([{"role": "user", "content": "Reply OK."}], max_tokens=64))
        if not content.strip():
            raise ValueError("Empty stream")
        return {}

    def structured():
        data = json.loads(azure_client.chat_completion(
            [{"role": "user", "content": 'Reply with the JSON object {"ok":true}.'}],
            max_tokens=64, response_format={"type": "json_object"},
        ))
        if not isinstance(data, dict) or data.get("ok") is not True:
            raise ValueError("Unexpected JSON")
        return {}

    def vectors():
        params = embedding_params()
        q = vectorizer.vectorize_questions(["Test question?"], **params)
        d = vectorizer.vectorize_documents([{"text": "Test passage."}], **params)
        vectorizer.verify_vector_consistency(q, 1)
        vectorizer.verify_vector_consistency(d, 1)
        if q.shape != d.shape:
            raise ValueError("Different query and document dimensions")
        return {"dimension": q.shape[1]}

    for label, action in (("text", text), ("stream", stream), ("json", structured), ("vectors", vectors)):
        check(label, action)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe", action="store_true", help="Run synthetic generation and embedding requests. May incur costs.")
    try:
        report = inspect_models(parser.parse_args(argv).probe)
    except Exception as exc:
        report = {"configured": False, "error": type(exc).__name__}
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return int(not report["configured"] or any(not check["ok"] for check in report["checks"].values()))


if __name__ == "__main__":
    raise SystemExit(main())
