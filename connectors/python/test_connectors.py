from hashlib import sha256
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from urllib.error import HTTPError

from byrag_connector import Connector, Item, submit_batch
from byrag_sources import GRAPH, drive_files, graph_request, mounted_files


class FakeAPI:
    def __init__(self, data=b"original"):
        self.log = []
        self.row = {"origin":"account", "object_key":"id", "sha256":sha256(data).hexdigest(),
                    "revision_id":"rev1", "document_id":"doc", "acl_seq":7, "display_name":"policy.txt"}

    def __call__(self, route, body=None, mime=None):
        if not body:
            return {"revisions":[self.row]}
        if route.endswith("/stage"):
            self.log.append(("stage", body))
            return {"candidates":[{"document_id":"doc"}]}
        self.log.append((route, json.loads(body)))
        return {"applied":True}


class Contracts(unittest.TestCase):
    def test_unchanged_bytes_still_refresh_access(self):
        api = FakeAPI()
        c = Connector("account",api)
        c.reconcile([Item("id","policy.txt",b"original",("alice",))],apply=True)
        self.assertEqual(len(api.log),1)
        rule = api.log[0][1]
        self.assertEqual(rule["allow_users"],["alice"])
        self.assertEqual(rule["seq"],8)
        self.assertEqual(rule["content_sha256"],api.row["sha256"])

    def test_changed_data_invalidates_then_stages_without_publishing(self):
        api = FakeAPI()
        Connector("account",api).reconcile([Item("id","policy.txt",b"updated",("alice",))],apply=True)
        self.assertEqual([r for r,_ in api.log],["/api/documents/acl","stage","/api/documents/acl"])
        self.assertFalse(api.log[0][1]["complete"])
        self.assertIn(b"rev1",api.log[1][1])
        self.assertEqual(api.log[2][1]["seq"],9)

    def test_preview_and_missing_object(self):
        api = FakeAPI()
        c = Connector("account",api)
        c.reconcile([])
        self.assertEqual(api.log,[])
        c.reconcile([],apply=True)
        self.assertEqual(api.log[0][1]["expires_ms"],0)

    def test_interrupted_scan_never_means_complete(self):
        api = FakeAPI()
        def failed():
            raise OSError("offline")
            yield
        with self.assertRaises(OSError):
            Connector("account",api).reconcile(failed(),apply=True)
        self.assertEqual(api.log,[])

    def test_membership_only(self):
        api = FakeAPI()
        Connector("account",api).group("team", 8, 10000, [])
        self.assertEqual(api.log,[("/api/documents/groups",{"origin":"account","group_id":"team",
                                                              "seq":8,"expires_ms":10000,"members":[]})])

    def test_manifest_must_match_parts(self):
        with self.assertRaises(ValueError):
            submit_batch([("x.txt",b"a","同名.txt")],{},transport=FakeAPI())

    def test_graph_delegated_paging_nested_folder_and_access_loss(self):
        def fetch(url,content=False):
            if "/me?" in url: return {"id":"abc"}
            if url.endswith("/root/children"):
                return {"value":[{"id":"sub","folder":{}}],"@odata.nextLink":GRAPH+"/next"}
            if url.endswith("/next"): return {"value":[{"name":"outside.txt","remoteItem":{}}]}
            if url.endswith("/sub/children"):
                return {"value":[dict(id=i,name="policy.txt",file={},eTag="e1") for i in ("a","b")]}
            if url.endswith("/b/content"): raise HTTPError(url,403,"denied",{},None)
            if content: return b"policy"
            return {"eTag":"e1"}
        self.assertEqual(list(drive_files("drive","root","abc","alice",fetch)),
                         [Item("drive/a","policy.txt",b"policy",("alice",))])
        with self.assertRaises(PermissionError):
            list(drive_files("drive","root","other","alice",fetch))

    def test_graph_origin_is_pinned(self):
        with self.assertRaises(ValueError):
            graph_request("https://example.invalid/v1.0/folders")

    @unittest.skipIf(os.name=="nt","POSIX fixture for a mounted share")
    def test_mounted_files_rename_links_distinct_names(self):
        import pwd
        user = pwd.getpwuid(os.geteuid()).pw_name
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root/"dept").mkdir()
            (root/"policy.txt").write_bytes(b"one")
            (root/"dept"/"policy.txt").write_bytes(b"two")
            (root/"skip.txt").symlink_to(root/"policy.txt")
            before = list(mounted_files(root,user,"alice"))
            self.assertEqual(len(before),2)
            self.assertEqual(len({v.key for v in before}),2)
            (root/"policy.txt").rename(root/"name.txt")
            after = list(mounted_files(root,user,"alice"))
            self.assertEqual(before[0].key,after[0].key)
            with self.assertRaises(PermissionError):
                list(mounted_files(root,user+"-mismatch","alice"))

    @unittest.skipIf(os.name == "nt", "POSIX fixture for a mounted share")
    def test_inconsistent_mount_data_aborts_without_staging_or_inferred_removal(self):
        import pwd
        user = pwd.getpwuid(os.geteuid()).pw_name
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            path = root / "policy.txt"
            api = FakeAPI()
            connector = Connector("account", api)
            path.write_bytes(b"old text\x00\x00")
            with self.assertRaisesRegex(ValueError, "NUL"):
                connector.reconcile(mounted_files(root, user, "alice"), apply=True)
            with patch("byrag_sources.read_limited", return_value=b"short"):
                with self.assertRaisesRegex(RuntimeError, "changed"):
                    connector.reconcile(mounted_files(root, user, "alice"), apply=True)
            self.assertEqual(api.log, [])
            path.rename(root / "policy.pdf")
            self.assertEqual(next(mounted_files(root, user, "alice")).content, b"old text\x00\x00")

    def test_download_redirect_does_not_forward_auth(self):
        from io import BytesIO
        reqs = []
        def open_request(req,timeout):
            reqs.append(req)
            if len(reqs)==1:
                raise HTTPError(req.full_url,302,"Found",{"Location":"https://files.example.org/file"},None)
            return BytesIO(b"hello")
        with patch.dict(os.environ,GRAPH_TOKEN="synthetic"),patch("urllib.request.build_opener") as opener:
            opener.return_value.open.side_effect=open_request
            self.assertEqual(graph_request(GRAPH+"/me/drive/root/content",True),b"hello")
        self.assertIsNone(reqs[1].get_header("Authorization"))
