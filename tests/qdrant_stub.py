"""HTTP-level Qdrant double for unit tests. Tests never use configured collections."""

import json

import httpx
import numpy as np

from vector_store import QdrantVectorStore


class QdrantStub:
    def __init__(self):
        self.points = {}
        self.config = {}
        self.fail = ""
        self.calls = []
        self.store = QdrantVectorStore(url="http://qdrant.test", api_key="", collection_prefix="test")
        self.store.close()
        self.store._client = httpx.Client(base_url="http://qdrant.test", transport=httpx.MockTransport(self.handle))

    @staticmethod
    def matches(payload, filt):
        def match(clause):
            if "is_empty" in clause:
                return payload.get(clause["is_empty"]["key"]) is None
            actual = payload.get(clause["key"])
            wanted = clause["match"]
            return actual in wanted["any"] if "any" in wanted else actual == wanted["value"]

        return all(map(match, filt["must"])) and (not filt.get("should") or any(map(match, filt["should"])))

    def handle(self, req):
        path = req.url.path
        self.calls.append((req.method, path))
        if self.fail and self.fail in path:
            return httpx.Response(503)
        if path == "/collections":
            return httpx.Response(200, json={"result": {}})
        _, _, name, *rest = path.split("/")
        data = json.loads(req.content) if req.content else {}
        action = "/".join(rest)
        result = True
        if not action and req.method == "PUT":
            self.config[name] = data
            self.points[name] = {}
        elif name not in self.points:
            return httpx.Response(404)
        elif not action:
            result = {"config": {"params": self.config[name]}}
        elif action == "points":
            assert req.url.params["wait"] == "true"
            for point in data["points"]:
                self.points[name][point["id"]] = point
        elif action != "index":
            points = [p for p in self.points[name].values() if self.matches(p["payload"], data["filter"])]
            if action == "points/count":
                result = {"count": len(points)}
            elif action == "points/scroll":
                start = data.get("offset", 0)
                end = start + data["limit"]
                result = {"points": points[start:end], "next_page_offset": end if end < len(points) else None}
            elif action == "points/delete":
                for point in points:
                    del self.points[name][point["id"]]
            elif action == "points/query":
                hits = [
                    {"score": float(np.dot(data["query"], p["vector"])), "payload": p["payload"]}
                    for p in points
                ]
                result = {"points": sorted(hits, key=lambda x: -x["score"])[:data["limit"]]}
            else:
                raise AssertionError(path)
        return httpx.Response(200, json={"result": result})
