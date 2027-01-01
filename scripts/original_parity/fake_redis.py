#!/usr/bin/env python3
"""Minimal in-memory RESP2 Redis server (pure Python stdlib) for hermetic tests.

Supports the commands used by BY_RAG (`job_queue.py`, `runtime_cache.py`, and
Rust `redis` crate clients):
    PING, ECHO, SELECT, AUTH, CLIENT (SETINFO/SETNAME/GETNAME/ID), HELLO
    SET (EX/PX/NX/XX), SETEX, PSETEX, GET, DEL, EXISTS, UNLINK, INCR, DECR,
    EXPIRE, TTL, PTTL, PERSIST, TYPE, KEYS, SCAN
    LPUSH, RPUSH, LRANGE, LLEN, LTRIM, LREM, RPOP, LPOP, BRPOP, BLPOP
    HSET, HGET, HGETALL, HDEL (small hash support for defensive compatibility)

Lists are stored in Redis order: LPUSH prepends to the head (index 0) and BRPOP
pops from the tail (right side), matching real Redis semantics and
`LPUSH byrag:jobs:queue` + `BRPOP byrag:jobs:queue` FIFO behavior.
"""

from __future__ import annotations

import fnmatch
import socketserver
import threading
import time
from typing import Dict, List, Optional, Tuple, Union

EntryValue = Union[str, List[str], Dict[str, str]]


def _now() -> float:
    return time.monotonic()


class FakeRedisStore:
    """Thread-safe key/value store with TTLs and blocking-pop condition."""

    def __init__(self) -> None:
        self.cond = threading.Condition()
        self.data: Dict[str, EntryValue] = {}
        self.expires: Dict[str, float] = {}
        self.command_log: List[List[str]] = []

    def _expired(self, key: str) -> bool:
        exp = self.expires.get(key)
        if exp is not None and _now() >= exp:
            self.data.pop(key, None)
            self.expires.pop(key, None)
            return True
        return False

    def _live(self, key: str) -> Optional[EntryValue]:
        if key not in self.data or self._expired(key):
            return None
        return self.data[key]

    def _set_key(self, key: str, value: EntryValue, ttl: Optional[float]) -> None:
        self.data[key] = value
        if ttl is not None and ttl > 0:
            self.expires[key] = _now() + ttl
        else:
            self.expires.pop(key, None)
        self.cond.notify_all()

    def execute(self, args: List[str]) -> bytes:
        with self.cond:
            self.command_log.append(list(args))
            if not args:
                return err("empty command")
            cmd = args[0].upper()
            try:
                handler = getattr(self, f"_cmd_{cmd.lower()}", None)
                if handler is None:
                    return err(f"unknown command '{args[0]}'")
                return handler(args[1:])
            except IndexError:
                return err(f"wrong number of arguments for '{args[0].lower()}' command")
            except Exception as exc:  # noqa: BLE001
                return err(f"ERR {exc}")

    # --- Connection / server commands ----------------------------------------

    def _cmd_ping(self, a: List[str]) -> bytes:
        if a:
            return bulk(a[0].encode("utf-8"))
        return b"+PONG\r\n"

    def _cmd_echo(self, a: List[str]) -> bytes:
        return bulk(a[0].encode("utf-8"))

    def _cmd_select(self, a: List[str]) -> bytes:
        return b"+OK\r\n"

    def _cmd_auth(self, a: List[str]) -> bytes:
        return b"+OK\r\n"

    def _cmd_client(self, a: List[str]) -> bytes:
        sub = a[0].upper() if a else ""
        if sub == "SETINFO":
            return b"+OK\r\n"
        if sub == "SETNAME":
            return b"+OK\r\n"
        if sub == "GETNAME":
            return b"$-1\r\n"
        if sub == "ID":
            return integer(1)
        return b"+OK\r\n"

    def _cmd_hello(self, a: List[str]) -> bytes:
        # RESP2 reply to HELLO 2 (map-like flat array)
        return array([
            bulk(b"server"), bulk(b"redis"), bulk(b"version"), bulk(b"7.0.0"),
            bulk(b"proto"), integer(2), bulk(b"id"), integer(1),
            bulk(b"mode"), bulk(b"standalone"), bulk(b"role"), bulk(b"master"),
        ])

    def _cmd_command(self, a: List[str]) -> bytes:
        return b"*0\r\n"

    def _cmd_info(self, a: List[str]) -> bytes:
        return bulk(b"# Server\r\nredis_version:7.0.0\r\n")

    def _cmd_flushall(self, a: List[str]) -> bytes:
        self.data.clear()
        self.expires.clear()
        return b"+OK\r\n"

    def _cmd_dbsize(self, a: List[str]) -> bytes:
        for k in list(self.data.keys()):
            self._expired(k)
        return integer(len(self.data))

    # --- String / key commands -----------------------------------------------

    def _cmd_set(self, a: List[str]) -> bytes:
        key, val = a[0], a[1]
        ttl: Optional[float] = None
        nx = False
        xx = False
        i = 2
        while i < len(a):
            opt = a[i].upper()
            if opt == "EX":
                ttl = float(a[i + 1])
                i += 2
            elif opt == "PX":
                ttl = float(a[i + 1]) / 1000.0
                i += 2
            elif opt == "NX":
                nx = True
                i += 1
            elif opt == "XX":
                xx = True
                i += 1
            else:
                i += 1
        existing = self._live(key)
        if nx and existing is not None:
            return b"$-1\r\n"
        if xx and existing is None:
            return b"$-1\r\n"
        self._set_key(key, val, ttl)
        return b"+OK\r\n"

    def _cmd_setex(self, a: List[str]) -> bytes:
        key, seconds, val = a[0], float(a[1]), a[2]
        self._set_key(key, val, seconds)
        return b"+OK\r\n"

    def _cmd_psetex(self, a: List[str]) -> bytes:
        key, ms, val = a[0], float(a[1]) / 1000.0, a[2]
        self._set_key(key, val, ms)
        return b"+OK\r\n"

    def _cmd_get(self, a: List[str]) -> bytes:
        v = self._live(a[0])
        if v is None or isinstance(v, (list, dict)):
            return b"$-1\r\n"
        return bulk(v.encode("utf-8"))

    def _cmd_del(self, a: List[str]) -> bytes:
        n = 0
        for key in a:
            if self._live(key) is not None:
                self.data.pop(key, None)
                self.expires.pop(key, None)
                n += 1
        return integer(n)

    _cmd_unlink = _cmd_del

    def _cmd_exists(self, a: List[str]) -> bytes:
        return integer(sum(1 for k in a if self._live(k) is not None))

    def _cmd_incr(self, a: List[str]) -> bytes:
        key = a[0]
        cur = self._live(key)
        val = int(cur) + 1 if isinstance(cur, str) and cur.lstrip("-").isdigit() else (1 if cur is None else None)
        if val is None:
            return err("ERR value is not an integer or out of range")
        ttl_left = None
        exp = self.expires.get(key)
        if exp is not None:
            ttl_left = max(0.001, exp - _now())
        self._set_key(key, str(val), ttl_left)
        return integer(val)

    def _cmd_decr(self, a: List[str]) -> bytes:
        return self._decr_impl(a)

    def _decr_impl(self, a: List[str]) -> bytes:
        key = a[0]
        cur = self._live(key)
        val = int(cur) - 1 if cur is None or isinstance(cur, str) else 0
        self._set_key(key, str(val), None)
        return integer(val)

    def _cmd_expire(self, a: List[str]) -> bytes:
        key, sec = a[0], float(a[1])
        if self._live(key) is None:
            return integer(0)
        self.expires[key] = _now() + sec
        return integer(1)

    def _cmd_ttl(self, a: List[str]) -> bytes:
        key = a[0]
        if self._live(key) is None:
            return integer(-2)
        exp = self.expires.get(key)
        if exp is None:
            return integer(-1)
        return integer(max(0, int(round(exp - _now()))))

    def _cmd_pttl(self, a: List[str]) -> bytes:
        key = a[0]
        if self._live(key) is None:
            return integer(-2)
        exp = self.expires.get(key)
        if exp is None:
            return integer(-1)
        return integer(max(0, int((exp - _now()) * 1000)))

    def _cmd_type(self, a: List[str]) -> bytes:
        v = self._live(a[0])
        if v is None:
            return b"+none\r\n"
        if isinstance(v, list):
            return b"+list\r\n"
        if isinstance(v, dict):
            return b"+hash\r\n"
        return b"+string\r\n"

    def _cmd_keys(self, a: List[str]) -> bytes:
        pat = a[0]
        matched = [k for k in list(self.data.keys()) if self._live(k) is not None and fnmatch.fnmatchcase(k, pat)]
        return array([bulk(k.encode("utf-8")) for k in sorted(matched)])

    def _cmd_scan(self, a: List[str]) -> bytes:
        cursor = int(a[0])
        pattern = "*"
        count = 1000
        i = 1
        while i < len(a):
            if a[i].upper() == "MATCH" and i + 1 < len(a):
                pattern = a[i + 1]
                i += 2
            elif a[i].upper() == "COUNT" and i + 1 < len(a):
                count = int(a[i + 1])
                i += 2
            else:
                i += 1
        live_keys = sorted(k for k in list(self.data.keys()) if self._live(k) is not None)
        if cursor >= len(live_keys):
            return array([bulk(b"0"), array([])])
        slice_keys = live_keys[cursor:cursor + max(count, 10)]
        next_cursor = cursor + len(slice_keys)
        if next_cursor >= len(live_keys):
            next_cursor = 0
        matched = [k for k in slice_keys if fnmatch.fnmatchcase(k, pattern)]
        return array([bulk(str(next_cursor).encode()), array([bulk(k.encode()) for k in matched])])

    # --- List commands --------------------------------------------------------

    def _get_list(self, key: str) -> List[str]:
        v = self._live(key)
        if v is None:
            return []
        if not isinstance(v, list):
            raise ValueError("WRONGTYPE Operation against a key holding the wrong kind of value")
        return v

    def _cmd_lpush(self, a: List[str]) -> bytes:
        key = a[0]
        items = a[1:]
        lst = list(self._get_list(key))
        for item in items:
            lst.insert(0, item)
        exp = self.expires.get(key)
        ttl = max(0.001, exp - _now()) if exp is not None else None
        self._set_key(key, lst, ttl)
        return integer(len(lst))

    def _cmd_rpush(self, a: List[str]) -> bytes:
        key = a[0]
        lst = list(self._get_list(key)) + list(a[1:])
        exp = self.expires.get(key)
        ttl = max(0.001, exp - _now()) if exp is not None else None
        self._set_key(key, lst, ttl)
        return integer(len(lst))

    def _cmd_llen(self, a: List[str]) -> bytes:
        return integer(len(self._get_list(a[0])))

    def _cmd_lrange(self, a: List[str]) -> bytes:
        key, start_s, stop_s = a[0], int(a[1]), int(a[2])
        lst = self._get_list(key)
        n = len(lst)
        start = start_s if start_s >= 0 else max(0, n + start_s)
        stop = stop_s if stop_s >= 0 else n + stop_s
        if start >= n or stop < start or stop < 0:
            return array([])
        return array([bulk(x.encode("utf-8")) for x in lst[start:stop + 1]])

    def _cmd_ltrim(self, a: List[str]) -> bytes:
        key, start_s, stop_s = a[0], int(a[1]), int(a[2])
        lst = self._get_list(key)
        n = len(lst)
        start = start_s if start_s >= 0 else max(0, n + start_s)
        stop = stop_s if stop_s >= 0 else n + stop_s
        new_list = lst[start:stop + 1] if start < n and stop >= start and stop >= 0 else []
        if not new_list:
            self.data.pop(key, None)
            self.expires.pop(key, None)
        else:
            self.data[key] = new_list
        return b"+OK\r\n"

    def _cmd_lrem(self, a: List[str]) -> bytes:
        key, count_s, target = a[0], int(a[1]), a[2]
        lst = list(self._get_list(key))
        removed = 0
        if count_s == 0:
            new_lst = []
            for x in lst:
                if x == target:
                    removed += 1
                else:
                    new_lst.append(x)
        elif count_s > 0:
            new_lst = []
            for x in lst:
                if x == target and removed < count_s:
                    removed += 1
                else:
                    new_lst.append(x)
        else:
            remaining = -count_s
            rev_new = []
            for x in reversed(lst):
                if x == target and removed < remaining:
                    removed += 1
                else:
                    rev_new.append(x)
            new_lst = list(reversed(rev_new))
        if not new_lst:
            self.data.pop(key, None)
            self.expires.pop(key, None)
        else:
            self.data[key] = new_lst
        return integer(removed)

    def _pop_right(self, key: str) -> Optional[str]:
        lst = self._get_list(key)
        if not lst:
            return None
        val = lst.pop()
        if not lst:
            self.data.pop(key, None)
            self.expires.pop(key, None)
        else:
            self.data[key] = lst
        return val

    def _cmd_rpop(self, a: List[str]) -> bytes:
        val = self._pop_right(a[0])
        return b"$-1\r\n" if val is None else bulk(val.encode("utf-8"))

    def _cmd_lpop(self, a: List[str]) -> bytes:
        lst = self._get_list(a[0])
        if not lst:
            return b"$-1\r\n"
        val = lst.pop(0)
        if lst:
            self.data[a[0]] = lst
        else:
            self.data.pop(a[0], None)
        return bulk(val.encode("utf-8"))

    def _cmd_brpop(self, a: List[str]) -> bytes:
        keys = a[:-1]
        timeout = float(a[-1])
        deadline = _now() + timeout if timeout > 0 else None
        while True:
            for key in keys:
                val = self._pop_right(key)
                if val is not None:
                    return array([bulk(key.encode("utf-8")), bulk(val.encode("utf-8"))])
            remaining = (deadline - _now()) if deadline is not None else 1.0
            if remaining <= 0:
                return b"*-1\r\n"
            self.cond.wait(timeout=min(remaining, 0.2))

    def _cmd_blpop(self, a: List[str]) -> bytes:
        keys = a[:-1]
        timeout = float(a[-1])
        deadline = _now() + timeout if timeout > 0 else None
        while True:
            for key in keys:
                lst = self._get_list(key)
                if lst:
                    val = lst.pop(0)
                    self.data[key] = lst
                    return array([bulk(key.encode("utf-8")), bulk(val.encode("utf-8"))])
            remaining = (deadline - _now()) if deadline is not None else 1.0
            if remaining <= 0:
                return b"*-1\r\n"
            self.cond.wait(timeout=min(remaining, 0.2))

    # --- Hash commands (small support) ----------------------------------------

    def _cmd_hset(self, a: List[str]) -> bytes:
        key = a[0]
        v = self._live(key)
        d: Dict[str, str] = dict(v) if isinstance(v, dict) else {}
        added = 0
        for i in range(1, len(a) - 1, 2):
            if a[i] not in d:
                added += 1
            d[a[i]] = a[i + 1]
        self._set_key(key, d, None)
        return integer(added)

    def _cmd_hget(self, a: List[str]) -> bytes:
        v = self._live(a[0])
        if not isinstance(v, dict) or a[1] not in v:
            return b"$-1\r\n"
        return bulk(v[a[1]].encode("utf-8"))


def bulk(b: bytes) -> bytes:
    return b"$" + str(len(b)).encode() + b"\r\n" + b + b"\r\n"


def integer(n: int) -> bytes:
    return f":{n}\r\n".encode()


def err(msg: str) -> bytes:
    clean = msg if msg.startswith("ERR ") else f"ERR {msg}"
    return f"-{clean}\r\n".encode("utf-8", errors="replace")


def array(items: List[bytes]) -> bytes:
    return f"*{len(items)}\r\n".encode() + b"".join(items)


def _read_line(rfile) -> bytes:
    line = rfile.readline()
    if not line:
        raise EOFError
    return line


def read_resp_command(rfile) -> Optional[List[str]]:
    """Read one RESP array of bulk strings (or inline command)."""
    first = _read_line(rfile)
    if first.startswith(b"*"):
        count = int(first[1:].strip())
        if count < 0:
            return None
        parts: List[str] = []
        for _ in range(count):
            hdr = _read_line(rfile)
            if not hdr.startswith(b"$"):
                raise ValueError(f"expected bulk header, got {hdr!r}")
            length = int(hdr[1:].strip())
            payload = rfile.read(length)
            rfile.read(2)  # \r\n
            parts.append(payload.decode("utf-8", errors="replace"))
        return parts
    # Inline command fallback
    text = first.decode("utf-8", errors="replace").strip()
    return text.split() if text else None


class _RedisHandler(socketserver.StreamRequestHandler):
    def handle(self) -> None:
        self.connection.settimeout(None)
        store: FakeRedisStore = self.server.store  # type: ignore[attr-defined]
        try:
            while True:
                try:
                    args = read_resp_command(self.rfile)
                except (EOFError, ConnectionResetError, BrokenPipeError, TimeoutError):
                    break
                if args is None:
                    break
                reply = store.execute(args)
                try:
                    self.wfile.write(reply)
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, OSError):
                    break
        except Exception:
            pass


class FakeRedisServer(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, host: str = "127.0.0.1", port: int = 0) -> None:
        self.store = FakeRedisStore()
        super().__init__((host, port), _RedisHandler)

    @property
    def port(self) -> int:
        return self.server_address[1]

    @property
    def url(self) -> str:
        return f"redis://127.0.0.1:{self.port}/0"

    def start_background(self) -> threading.Thread:
        t = threading.Thread(target=self.serve_forever, name=f"fake-redis-{self.port}", daemon=True)
        t.start()
        return t

    def stop(self) -> None:
        try:
            with self.store.cond:
                self.store.cond.notify_all()
            self.shutdown()
        finally:
            self.server_close()


if __name__ == "__main__":
    import sys
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    srv = FakeRedisServer(port=port)
    print(f"FakeRedis listening on {srv.url}", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        srv.stop()
