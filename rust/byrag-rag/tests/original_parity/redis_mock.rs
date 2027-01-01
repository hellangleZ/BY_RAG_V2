//! Minimal pure-std/tokio RESP2 Redis server for hermetic Redis-mode job & cache tests.
//! Supports LPUSH/BRPOP, SET/SETEX (with EX/PX), GET, DEL, INCR, LRANGE, LTRIM, LREM,
//! EXISTS, KEYS, SCAN, HSET/HGET/HGETALL. Records every command name for assertions.

#![allow(dead_code)]

use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::net::{TcpListener, TcpStream};

#[derive(Clone)]
enum RedisVal {
    Str(String),
    List(Vec<String>),
    Hash(HashMap<String, String>),
}

pub struct RedisData {
    kv: HashMap<String, (RedisVal, Option<Instant>)>,
    pub pushed_queue_keys: Vec<String>,
}

pub struct FakeRedisServer {
    pub url: String,
    pub data: Arc<Mutex<RedisData>>,
}

impl FakeRedisServer {
    pub async fn start() -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("redis mock bind");
        let addr = listener.local_addr().expect("redis mock addr");
        let data = Arc::new(Mutex::new(RedisData {
            kv: HashMap::new(),
            pushed_queue_keys: Vec::new(),
        }));
        let data_loop = data.clone();
        tokio::spawn(async move {
            while let Ok((stream, _)) = listener.accept().await {
                let d = data_loop.clone();
                tokio::spawn(async move {
                    let _ = serve_client(stream, d).await;
                });
            }
        });
        Self {
            url: format!("redis://{addr}/0"),
            data,
        }
    }

    pub fn get_string(&self, key: &str) -> Option<String> {
        let mut g = self.data.lock().unwrap();
        match get_live(&mut g, key) {
            Some(RedisVal::Str(s)) => Some(s),
            _ => None,
        }
    }

    pub fn get_json(&self, key: &str) -> Option<serde_json::Value> {
        self.get_string(key).and_then(|s| serde_json::from_str(&s).ok())
    }

    pub fn lrange(&self, key: &str, start: i64, stop: i64) -> Vec<String> {
        let mut g = self.data.lock().unwrap();
        let Some(RedisVal::List(list)) = get_live(&mut g, key) else {
            return Vec::new();
        };
        slice_list(&list, start, stop)
    }

    pub fn hgetall(&self, key: &str) -> HashMap<String, String> {
        let mut g = self.data.lock().unwrap();
        match get_live(&mut g, key) {
            Some(RedisVal::Hash(h)) => h,
            _ => HashMap::new(),
        }
    }
}

fn get_live(d: &mut RedisData, key: &str) -> Option<RedisVal> {
    if let Some((_, Some(exp))) = d.kv.get(key) {
        if Instant::now() >= *exp {
            d.kv.remove(key);
            return None;
        }
    }
    d.kv.get(key).map(|(v, _)| v.clone())
}

fn slice_list(list: &[String], start: i64, stop: i64) -> Vec<String> {
    let n = list.len() as i64;
    let s = if start >= 0 { start } else { (n + start).max(0) };
    let e = if stop >= 0 { stop } else { n + stop };
    if s >= n || e < s || e < 0 {
        return Vec::new();
    }
    list[s as usize..=(e.min(n - 1)) as usize].to_vec()
}

fn bulk(s: &str) -> Vec<u8> {
    format!("${}\r\n{}\r\n", s.len(), s).into_bytes()
}

fn simple(s: &str) -> Vec<u8> {
    format!("+{s}\r\n").into_bytes()
}

fn int_reply(n: i64) -> Vec<u8> {
    format!(":{n}\r\n").into_bytes()
}

fn nil_reply() -> Vec<u8> {
    b"$-1\r\n".to_vec()
}

fn array_reply(items: Vec<Vec<u8>>) -> Vec<u8> {
    let mut out = format!("*{}\r\n", items.len()).into_bytes();
    for it in items {
        out.extend_from_slice(&it);
    }
    out
}

async fn read_command(reader: &mut BufReader<tokio::net::tcp::OwnedReadHalf>) -> Option<Vec<String>> {
    let mut line = String::new();
    let n = reader.read_line(&mut line).await.ok()?;
    if n == 0 {
        return None;
    }
    let trimmed = line.trim();
    if !trimmed.starts_with('*') {
        return Some(trimmed.split_whitespace().map(str::to_string).collect());
    }
    let count: usize = trimmed[1..].parse().ok()?;
    let mut args = Vec::with_capacity(count);
    for _ in 0..count {
        let mut hdr = String::new();
        if reader.read_line(&mut hdr).await.ok()? == 0 {
            return None;
        }
        let len: usize = hdr.trim().trim_start_matches('$').parse().ok()?;
        let mut buf = vec![0u8; len + 2];
        reader.read_exact(&mut buf).await.ok()?;
        args.push(String::from_utf8_lossy(&buf[..len]).to_string());
    }
    Some(args)
}

async fn serve_client(stream: TcpStream, data: Arc<Mutex<RedisData>>) -> std::io::Result<()> {
    let (read_half, mut write_half) = stream.into_split();
    let mut reader = BufReader::new(read_half);
    while let Some(args) = read_command(&mut reader).await {
        if args.is_empty() {
            continue;
        }
        let cmd_upper = args[0].to_ascii_uppercase();
        let reply = {
            let mut g = data.lock().unwrap();
            match cmd_upper.as_str() {
                "LPUSH" if args.len() >= 2 => {
                    g.pushed_queue_keys.push(args[1].clone());
                }
                _ => {}
            }
            dispatch(&mut g, &cmd_upper, &args[1..])
        };
        // BRPOP: release lock and poll if no element available now.
        let bytes = if cmd_upper == "BRPOP" && reply == nil_reply() {
            let keys: Vec<String> = args[1..args.len() - 1].to_vec();
            let timeout_secs: f64 = args.last().and_then(|s| s.parse().ok()).unwrap_or(3.0);
            let deadline = if timeout_secs > 0.0 { Some(Instant::now() + Duration::from_secs_f64(timeout_secs)) } else { None };
            let mut found = None;
            loop {
                {
                    let mut g = data.lock().unwrap();
                    for k in &keys {
                        if let Some(RedisVal::List(mut list)) = get_live(&mut g, k) {
                            if !list.is_empty() {
                                let val = list.pop().unwrap();
                                if list.is_empty() {
                                    g.kv.remove(k);
                                } else {
                                    g.kv.insert(k.clone(), (RedisVal::List(list), None));
                                }
                                found = Some(array_reply(vec![bulk(k), bulk(&val)]));
                                break;
                            }
                        }
                    }
                }
                if found.is_some() {
                    break;
                }
                if let Some(dl) = deadline {
                    if Instant::now() >= dl {
                        break;
                    }
                }
                tokio::time::sleep(Duration::from_millis(30)).await;
            }
            found.unwrap_or_else(|| b"*-1\r\n".to_vec())
        } else {
            reply
        };
        write_half.write_all(&bytes).await?;
        write_half.flush().await?;
    }
    Ok(())
}

fn dispatch(d: &mut RedisData, cmd: &str, args: &[String]) -> Vec<u8> {
    match cmd {
        "PING" => simple("PONG"),
        "SELECT" | "AUTH" | "CLIENT" => simple("OK"),
        "HELLO" => array_reply(vec![bulk("server"), bulk("redis"), bulk("proto"), int_reply(2)]),
        "SET" => {
            let key = &args[0];
            let val = args[1].clone();
            let mut ttl: Option<Duration> = None;
            let mut nx = false;
            let mut xx = false;
            let mut i = 2;
            while i < args.len() {
                match args[i].to_ascii_uppercase().as_str() {
                    "EX" => {
                        ttl = args.get(i + 1).and_then(|s| s.parse::<u64>().ok()).map(Duration::from_secs);
                        i += 2;
                    }
                    "PX" => {
                        ttl = args.get(i + 1).and_then(|s| s.parse::<u64>().ok()).map(Duration::from_millis);
                        i += 2;
                    }
                    "NX" => {
                        nx = true;
                        i += 1;
                    }
                    "XX" => {
                        xx = true;
                        i += 1;
                    }
                    _ => i += 1,
                }
            }
            let exists = get_live(d, key).is_some();
            if (nx && exists) || (xx && !exists) {
                return nil_reply();
            }
            let exp = ttl.map(|t| Instant::now() + t);
            d.kv.insert(key.clone(), (RedisVal::Str(val), exp));
            simple("OK")
        }
        "SETEX" => {
            let secs: u64 = args[1].parse().unwrap_or(60);
            d.kv.insert(args[0].clone(), (RedisVal::Str(args[2].clone()), Some(Instant::now() + Duration::from_secs(secs))));
            simple("OK")
        }
        "GET" => match get_live(d, &args[0]) {
            Some(RedisVal::Str(s)) => bulk(&s),
            _ => nil_reply(),
        },
        "INCR" => {
            let cur = match get_live(d, &args[0]) {
                Some(RedisVal::Str(s)) => s.parse::<i64>().unwrap_or(0),
                _ => 0,
            } + 1;
            d.kv.insert(args[0].clone(), (RedisVal::Str(cur.to_string()), None));
            int_reply(cur)
        }
        "DEL" | "UNLINK" => {
            let mut n = 0;
            for k in args {
                if d.kv.remove(k).is_some() {
                    n += 1;
                }
            }
            int_reply(n)
        }
        "EXISTS" => {
            let mut n = 0;
            for k in args {
                if get_live(d, k).is_some() {
                    n += 1;
                }
            }
            int_reply(n)
        }
        "LPUSH" => {
            let key = &args[0];
            let mut list = match get_live(d, key) {
                Some(RedisVal::List(l)) => l,
                _ => Vec::new(),
            };
            for item in &args[1..] {
                list.insert(0, item.clone());
            }
            let len = list.len() as i64;
            d.kv.insert(key.clone(), (RedisVal::List(list), None));
            int_reply(len)
        }
        "RPUSH" => {
            let key = &args[0];
            let mut list = match get_live(d, key) {
                Some(RedisVal::List(l)) => l,
                _ => Vec::new(),
            };
            for item in &args[1..] {
                list.push(item.clone());
            }
            let len = list.len() as i64;
            d.kv.insert(key.clone(), (RedisVal::List(list), None));
            int_reply(len)
        }
        "LLEN" => match get_live(d, &args[0]) {
            Some(RedisVal::List(l)) => int_reply(l.len() as i64),
            _ => int_reply(0),
        },
        "LRANGE" => {
            let start: i64 = args[1].parse().unwrap_or(0);
            let stop: i64 = args[2].parse().unwrap_or(-1);
            match get_live(d, &args[0]) {
                Some(RedisVal::List(l)) => {
                    let sliced = slice_list(&l, start, stop);
                    array_reply(sliced.iter().map(|s| bulk(s)).collect())
                }
                _ => array_reply(vec![]),
            }
        }
        "LTRIM" => {
            let start: i64 = args[1].parse().unwrap_or(0);
            let stop: i64 = args[2].parse().unwrap_or(-1);
            if let Some(RedisVal::List(l)) = get_live(d, &args[0]) {
                let sliced = slice_list(&l, start, stop);
                d.kv.insert(args[0].clone(), (RedisVal::List(sliced), None));
            }
            simple("OK")
        }
        "LREM" => {
            let cnt: i64 = args[1].parse().unwrap_or(0);
            let target = &args[2];
            let mut removed = 0;
            if let Some(RedisVal::List(l)) = get_live(d, &args[0]) {
                let mut kept = Vec::new();
                for item in l {
                    if item == *target && (cnt == 0 || removed < cnt) {
                        removed += 1;
                    } else {
                        kept.push(item);
                    }
                }
                d.kv.insert(args[0].clone(), (RedisVal::List(kept), None));
            }
            int_reply(removed)
        }
        "KEYS" => {
            let pat = args[0].replace('*', "");
            let mut out = Vec::new();
            let keys: Vec<String> = d.kv.keys().cloned().collect();
            for k in keys {
                if get_live(d, &k).is_some() && (args[0] == "*" || k.contains(&pat)) {
                    out.push(bulk(&k));
                }
            }
            array_reply(out)
        }
        "SCAN" => {
            // Return all keys in a single page for simplicity (cursor 0 → cursor 0).
            let mut pat = "*".to_string();
            for i in 1..args.len() {
                if args[i].eq_ignore_ascii_case("MATCH") && i + 1 < args.len() {
                    pat = args[i + 1].clone();
                }
            }
            let mut out = Vec::new();
            let keys: Vec<String> = d.kv.keys().cloned().collect();
            for k in keys {
                if get_live(d, &k).is_none() {
                    continue;
                }
                if pat == "*" || k.starts_with(&pat.replace('*', "")) {
                    out.push(bulk(&k));
                }
            }
            array_reply(vec![bulk("0"), array_reply(out)])
        }
        "HSET" => {
            let mut map = match get_live(d, &args[0]) {
                Some(RedisVal::Hash(h)) => h,
                _ => HashMap::new(),
            };
            let mut added = 0;
            let mut i = 1;
            while i + 1 < args.len() {
                if !map.contains_key(&args[i]) {
                    added += 1;
                }
                map.insert(args[i].clone(), args[i + 1].clone());
                i += 2;
            }
            d.kv.insert(args[0].clone(), (RedisVal::Hash(map), None));
            int_reply(added)
        }
        "HGET" => match get_live(d, &args[0]) {
            Some(RedisVal::Hash(h)) => h.get(&args[1]).map(|v| bulk(v)).unwrap_or_else(nil_reply),
            _ => nil_reply(),
        },
        "HGETALL" => match get_live(d, &args[0]) {
            Some(RedisVal::Hash(h)) => {
                let mut items = Vec::new();
                for (k, v) in h {
                    items.push(bulk(&k));
                    items.push(bulk(&v));
                }
                array_reply(items)
            }
            _ => array_reply(vec![]),
        },
        "BRPOP" | "BLPOP" => {
            // Immediate availability check (blocking poll is handled by serve_client above).
            let keys = &args[..args.len().saturating_sub(1)];
            for k in keys {
                if let Some(RedisVal::List(mut l)) = get_live(d, k) {
                    if !l.is_empty() {
                        let val = if cmd == "BRPOP" { l.pop().unwrap() } else { l.remove(0) };
                        if l.is_empty() {
                            d.kv.remove(k);
                        } else {
                            d.kv.insert(k.clone(), (RedisVal::List(l), None));
                        }
                        return array_reply(vec![bulk(k), bulk(&val)]);
                    }
                }
            }
            b"*-1\r\n".to_vec()
        }
        "RPOP" => match get_live(d, &args[0]) {
            Some(RedisVal::List(mut l)) if !l.is_empty() => {
                let val = l.pop().unwrap();
                d.kv.insert(args[0].clone(), (RedisVal::List(l), None));
                bulk(&val)
            }
            _ => nil_reply(),
        },
        _ => simple("OK"),
    }
}
