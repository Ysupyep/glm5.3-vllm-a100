"""Small OpenAI-compatible streaming client. Uses direct HTTP(S), no retries/redirects."""
import http.client
import json
import socket
import time
from datetime import datetime, timezone
from urllib.parse import urlsplit


def stamp():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def endpoint(url):
    u = urlsplit(url)
    if (u.scheme not in ("http", "https") or not u.hostname or u.username is not None
            or u.query or u.fragment or not u.path.rstrip("/").endswith("/v1")):
        raise ValueError("请提供以 /v1 结尾且不含凭据或查询串的 base-url")
    return u


class HTTP:
    def __init__(self, args, key):
        self.args = args
        u = endpoint(args.base_url)
        self.open = http.client.HTTPSConnection if u.scheme == "https" else http.client.HTTPConnection
        self.host, self.port = u.hostname, u.port
        self.root = u.path.rstrip("/")[:-3]
        self.headers = {"Content-Type": "application/json", "Accept-Encoding": "identity"}
        if key:
            self.headers["Authorization"] = "Bearer " + key

    def fetch(self, path, data=None, timeout=12):
        con = self.open(self.host, self.port, timeout=min(self.args.connect_timeout, timeout))
        try:
            body = None if data is None else json.dumps(data, ensure_ascii=False).encode()
            con.connect()
            con.sock.settimeout(timeout)
            con.request("GET" if body is None else "POST", self.root + path, body, self.headers)
            with con.getresponse() as response:
                if response.status != 200:
                    raise ValueError(f"{path} HTTP {response.status}")
                raw = response.read(32 * 1024 * 1024 + 1)
                if len(raw) > 32 * 1024 * 1024:
                    raise ValueError(f"{path} 返回超过 32 MiB")
                if path == "/health":
                    return True
                if path == "/metrics":
                    return raw.decode("utf-8")
                return json.loads(raw)
        except (OSError, http.client.HTTPException, UnicodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"{path} 请求失败，{type(exc).__name__}") from None
        finally:
            con.close()

    def preflight(self):
        self.fetch("/health")
        v = self.fetch("/version")
        actual = v.get("version") if isinstance(v, dict) else None
        if not isinstance(actual, str) or actual.split("+")[0] != "0.31.0":
            raise ValueError("版本不符，期望 vLLM 0.31.0，已取消测试")
        models = self.fetch("/v1/models")
        model = self.args.model
        if not isinstance(models, dict) or not any(isinstance(m, dict) and m.get("id") == model
                    and m.get("max_model_len") == self.args.max_model_len for m in models.get("data", [])):
            raise ValueError(f"无法确认 {model} 和窗口 {self.args.max_model_len}")
        return {"version": actual, "model": model, "max_model_len": self.args.max_model_len}

    def count(self, messages):
        obj = self.fetch("/tokenize", {"model": self.args.model, "messages": messages}, timeout=240)
        n = obj.get("count") if isinstance(obj, dict) else None
        if n is None and isinstance(obj, dict) and isinstance(obj.get("tokens"), list):
            n = len(obj["tokens"])
        if type(n) is not int or n <= 0:
            raise ValueError("/tokenize 没有返回有效 token 数")
        return n

    def chat(self, messages, max_tokens=1024, extra=None, tools=None, tool_choice="auto",
             temperature=0, fixed=False):
        cfg = self.args
        data = dict(model=cfg.model, messages=messages, max_tokens=max_tokens, temperature=temperature,
                    stream=True, stream_options={"include_usage": True})
        if tools:
            data.update(tools=tools, tool_choice=tool_choice)
        data.update(extra or {})
        if fixed:
            data.update(ignore_eos=True, min_tokens=max_tokens)
        body = json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode()
        r = dict(started_at=stamp(), http_status=None, done=False, finish_reason=None, triggers=[],
                 content="", reasoning_content="", tool_calls=[], prompt_tokens=None, completion_tokens=None,
                 cached_tokens=None, total_tokens=None, max_tokens_requested=max_tokens, ttft_s=None,
                 first_content_s=None, first_reasoning_s=None, first_tool_s=None, elapsed_s=None,
                 max_gap_s=None, decode_s=None, decode_tps=None, token_chunks=0, stream_complete=False,
                 output_complete=False, usage_valid=False, accepted=False, error_text="", fixed=fixed)
        chunks, thoughts, calls = [], [], {}
        first = last = None
        t0 = time.perf_counter()
        con = self.open(self.host, self.port, timeout=min(cfg.connect_timeout, cfg.first_token_timeout, cfg.request_timeout))

        def flag(name):
            if name not in r["triggers"]:
                r["triggers"].append(name)

        def deadline():
            due, why = (t0 + cfg.first_token_timeout, "FIRST_TOKEN_TIMEOUT") if last is None else (
                last + cfg.idle_timeout, "STREAM_IDLE_TIMEOUT")
            if t0 + cfg.request_timeout <= due:
                return t0 + cfg.request_timeout, "REQUEST_TIMEOUT"
            return due, why

        def set_timeout(sock):
            remain = deadline()[0] - time.perf_counter()
            if remain <= 0:
                raise TimeoutError
            # An HTTP/1.0 server may already have closed its end with buffered data.
            if sock.fileno() >= 0:
                sock.settimeout(remain)

        def ingest(event, now):
            nonlocal first, last
            msg = json.loads(event)
            if msg.get("error"):
                flag("STREAM_ERROR_EVENT")
                return
            if msg.get("usage") is not None:
                usage = msg["usage"]
                for k in ("prompt_tokens", "completion_tokens", "total_tokens"):
                    if usage.get(k) is not None:
                        if type(usage[k]) is not int or usage[k] < 0:
                            raise ValueError
                        r[k] = usage[k]
                cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
                if type(cached) is int and cached >= 0:
                    r["cached_tokens"] = cached
            choices = msg.get("choices") or []
            if not choices:
                return
            if len(choices) != 1 or choices[0].get("index", 0) != 0:
                raise ValueError
            delta = choices[0].get("delta") or {}
            why = choices[0].get("finish_reason")
            elapsed = round(now - t0, 6)
            text = delta.get("content") or ""
            reason = delta.get("reasoning") or delta.get("reasoning_content") or ""
            if not isinstance(text, str) or not isinstance(reason, str):
                raise ValueError
            tool = False
            for part in delta.get("tool_calls") or []:
                idx = part.get("index", 0)
                if type(idx) is not int or not 0 <= idx < 128:
                    raise ValueError
                current = calls.setdefault(idx, {"id": "", "type": "function",
                                                  "function": {"name": "", "arguments": ""}})
                if part.get("id"):
                    if current["id"] and current["id"] != part["id"]:
                        raise ValueError
                    if not isinstance(part["id"], str):
                        raise ValueError
                    current["id"] = part["id"]
                if part.get("type") not in (None, "function"):
                    raise ValueError
                fn = part.get("function") or {}
                for k in ("name", "arguments"):
                    if fn.get(k):
                        current["function"][k] += fn[k]
                        tool = True
            if r["finish_reason"] and (text or reason or tool or why):
                raise ValueError
            if why:
                if not isinstance(why, str):
                    raise ValueError
                r["finish_reason"] = why
            if not (text or reason or tool):
                return
            for part, key in ((text, "first_content_s"), (reason, "first_reasoning_s"), (tool, "first_tool_s")):
                if part and r[key] is None:
                    r[key] = elapsed
            chunks.append(text)
            thoughts.append(reason)
            if first is None:
                first = now
                r["ttft_s"] = elapsed
            else:
                r["max_gap_s"] = max(r["max_gap_s"] or 0, round(now - last, 6))
            last = now
            r["token_chunks"] += 1

        connecting = True
        try:
            con.connect()
            connecting = False
            sock = con.sock
            set_timeout(sock)
            con.request("POST", self.root + "/v1/chat/completions", body, self.headers)
            set_timeout(sock)
            with con.getresponse() as resp:
                r["http_status"] = resp.status
                if resp.status != 200:
                    flag(f"HTTP_{resp.status}")
                else:
                    r["accepted"] = True
                    while not r["triggers"]:
                        set_timeout(sock)
                        line = resp.readline(4 * 1024 * 1024 + 1)
                        now = time.perf_counter()
                        if now >= deadline()[0]:
                            raise TimeoutError
                        if not line:
                            break
                        if len(line) > 4 * 1024 * 1024:
                            raise ValueError
                        if not line.startswith(b"data:"):
                            continue
                        event = line[5:].strip()
                        if event == b"[DONE]":
                            r["done"] = True
                            break
                        if event:
                            ingest(event, now)
        except (socket.timeout, TimeoutError):
            flag("CONNECT_TIMEOUT" if connecting else deadline()[1])
        except (http.client.HTTPException, OSError):
            flag("STREAM_INTERRUPTED" if r["accepted"] else "CONNECTION_ERROR")
        except (AttributeError, KeyError, IndexError, TypeError, ValueError, RecursionError):
            flag("BAD_SSE_EVENT")
        finally:
            con.close()

        r["elapsed_s"] = round(time.perf_counter() - t0, 6)
        r["content"] = "".join(chunks)
        r["reasoning_content"] = "".join(thoughts)
        r["tool_calls"] = [calls[i] for i in sorted(calls)]
        n = r["completion_tokens"]
        prompt = r["prompt_tokens"]
        has_usage = n is not None and prompt is not None
        r["usage_valid"] = (has_usage and 0 < n <= max_tokens and 0 < prompt
                            and r["total_tokens"] in (None, prompt+n)
                            and (r["cached_tokens"] is None or r["cached_tokens"] <= prompt))
        if first is not None:
            span = last - first
            r["decode_s"] = round(span, 6)
            if r["usage_valid"] and n > 1 and span >= 0.001:
                r["decode_tps"] = round((n - 1) / span, 3)
        r["stream_complete"] = bool(r["done"] and r["finish_reason"])
        if r["accepted"] and not r["triggers"]:
            if not r["done"]:
                flag("MISSING_DONE")
            if not r["finish_reason"]:
                flag("MISSING_FINISH_REASON")
            if not has_usage:
                flag("MISSING_USAGE")
            elif not r["usage_valid"]:
                flag("INCONSISTENT_USAGE")
            if fixed:
                if n != max_tokens or r["finish_reason"] != "length":
                    flag("FIXED_LENGTH_MISMATCH")
            elif r["finish_reason"] == "length":
                flag("TRUNCATED_OUTPUT")
            elif r["finish_reason"] != ("tool_calls" if calls else "stop"):
                flag("UNEXPECTED_FINISH_REASON")
            if not calls and not r["content"].strip() and not (fixed and r["reasoning_content"].strip()):
                flag("EMPTY_RESPONSE")
            if calls and not tools:
                flag("UNEXPECTED_TOOL_CALL")
            if calls and (set(calls) != set(range(len(calls))) or any(not x["id"] for x in calls.values())
                          or len({x["id"] for x in calls.values()}) != len(calls)):
                flag("INVALID_TOOL_ID")
        r["output_complete"] = r["stream_complete"] and not r["triggers"] and not fixed
        return r
