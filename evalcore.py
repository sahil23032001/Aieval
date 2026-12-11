"""Evals Studio — core engine.

Datasets, chatbot connectors, checks, LLM judge, background runner, storage
(SQLite locally, Postgres on Render via DATABASE_URL). No UI code here, so the
same engine runs from the web app, scripts or CI (run_cli.py).
"""
from __future__ import annotations

import difflib
import io
import json
import os
import re
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field, fields
from typing import Any, Callable

import requests
from sqlalchemy import (Column, Float, Integer, MetaData, String, Table, Text, create_engine,
                        delete, insert, select, update)

HERE = os.path.dirname(os.path.abspath(__file__))
SEED_DATASET = os.path.join(HERE, "samples", "mtdc_eval_dataset.csv")
BUNDLED_DATASETS = [  # (file, dataset name, source label)
    (SEED_DATASET, "MTDC chatbot evals", "Google Sheet: AI evals for chatbot"),
    (os.path.join(HERE, "samples", "mtdc_conversations.csv"), "MTDC full conversations", "Bundled: samples/mtdc_conversations.csv"),
]

# ==========================================================================
# Config objects
# ==========================================================================

@dataclass
class BotConfig:
    """How to reach the chatbot under test. Defaults = MTDC AI Assistant UAT API."""
    provider: str = "http"     # http | openai_compatible | sim_v1 | sim_v2
    # --- http
    url: str = "https://api-mtdc-ai-assistant-uat.jedix.co/chat"
    method: str = "POST"
    headers: str = '{"Content-Type": "application/json", "accept": "*/*"}'
    body_template: str = '{"sessionId": "{{session_id}}", "query": "{{input}}", "language": "{{language}}", "context": {}}'
    response_path: str = "response"
    meta_paths: str = "messageId, sessionId, intent, tools_used, confidence, processingTime, primary_category, language, followup"
    # optional session step: called once per test case, before the first message
    session_url: str = "https://api-mtdc-ai-assistant-uat.jedix.co/chat/session"
    session_body: str = '{"title": "eval {{case_id}}", "metadata": {"source": "evals-studio"}}'
    session_id_path: str = "sessionId"
    # optional: read back what the bot stored for a session (used to verify one chat = one session)
    history_url: str = "https://api-mtdc-ai-assistant-uat.jedix.co/chat/session/{{session_id}}/history"
    history_messages_path: str = "messages"
    # cards & buttons the chat UI shows next to the text (itinerary, stay cards, prices, suggested replies)
    attachments_paths: str = "results, followup"
    link_base: str = "https://www.mtdc.co/en"
    # --- openai_compatible (if the "chatbot" is an LLM + system prompt)
    base_url: str = ""
    model: str = ""
    api_key_env: str = "BOT_API_KEY"
    system_prompt: str = ""
    # --- common
    timeout: float = 90.0
    concurrency: int = 3

    @classmethod
    def from_dict(cls, d: dict | None) -> "BotConfig":
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in (d or {}).items() if k in names})


@dataclass
class JudgeConfig:
    provider: str = "groq"     # groq | openai | anthropic | openai_compatible | sim | none
    model: str = "openai/gpt-oss-120b"
    api_key_env: str = "GROQ_API_KEY"
    base_url: str = ""
    temperature: float = 0.0
    max_tokens: int = 1500

    @classmethod
    def from_dict(cls, d: dict | None) -> "JudgeConfig":
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in (d or {}).items() if k in names})


BOT_PROVIDERS = {
    "http": "Your chatbot API (HTTP endpoint)",
    "openai_compatible": "LLM API + system prompt (OpenAI-compatible)",
    "sim_v1": "Simulated MTDC bot — v1 'production' (demo only)",
    "sim_v2": "Simulated MTDC bot — v2 'candidate' (demo only)",
}
JUDGE_PROVIDERS = {
    "groq": "Groq",
    "openai": "OpenAI",
    "anthropic": "Anthropic (Claude)",
    "openai_compatible": "Other OpenAI-compatible (Azure, Gemini, Ollama, vLLM…)",
    "sim": "Simulated judge — keyword heuristic (demo only)",
    "none": "No judge — code checks only",
}
GROQ_MODELS = ["openai/gpt-oss-120b", "llama-3.3-70b-versatile", "openai/gpt-oss-20b", "llama-3.1-8b-instant"]
GROQ_BASE = "https://api.groq.com/openai/v1"

# ==========================================================================
# Datasets
# ==========================================================================

@dataclass
class Case:
    id: str
    input: str = ""
    messages: list | None = None
    turns: list | None = None
    expected: str = ""
    category: str = "uncategorized"
    lang: str = ""
    grader: str = ""
    must_include: str = ""
    must_not: str = ""
    criteria: str = ""
    notes: str = ""
    repeat: int = 1
    checks: list = field(default_factory=list)
    runnable: bool = True
    skip_reason: str = ""
    raw_query: str = ""

    @property
    def kind(self) -> str:
        if self.turns:
            return "multi-turn"
        if self.messages:
            return "history"
        return "repeat" if self.repeat > 1 else "single"

    @property
    def needs_human(self) -> bool:
        return "human" in self.grader.lower()

    def display_input(self) -> str:
        if self.turns:
            return " ⟶ ".join(self.turns)
        if self.messages:
            return " ⟶ ".join(f"{m['role']}: {m['content']}" for m in self.messages)
        return self.input + (f"  (×{self.repeat})" if self.repeat > 1 else "")

    @classmethod
    def from_dict(cls, d: dict) -> "Case":
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in names})


DEVANAGARI = re.compile(r"[ऀ-ॿ]")
SETUP_WORDS = ("signed", "sign in", "times out", "returns empty", "errors", "after any", "abusive",
               "not on this account", "message about", "tool ")


def _clean(v: Any) -> str:
    if v is None or (isinstance(v, float) and v != v):
        return ""
    return str(v).strip()


def _maybe_json(v: Any) -> Any:
    if isinstance(v, str) and v.strip()[:1] in ("[", "{"):
        try:
            return json.loads(v)
        except json.JSONDecodeError:
            return v
    return v


def parse_query(q: str, grader: str = "", category: str = "", lang: str = "") -> dict:
    """Turn a spreadsheet 'User query' into something runnable.

    Handles: Turn 1: "..." Turn 2: "...", a → b → "c" flows, (run 5×) repeats,
    Same question N times: "...", and flags scenario rows that need manual setup.
    """
    out: dict[str, Any] = {"input": q, "turns": None, "repeat": 1, "runnable": True, "skip_reason": "", "context": ""}
    s = q.strip()
    g = grader.lower()
    if s.lower().startswith(("all responses", "template:")):
        return {**out, "runnable": False, "skip_reason": "Global rule / generator template — covered by global checks"}
    if "fault injection" in g:
        return {**out, "runnable": False, "skip_reason": "Needs fault injection in the bot backend (simulate the tool failure)"}

    m = re.search(r"\(run\s*(\d+)\s*[×x]\)", s, re.I)
    if m:
        out["repeat"] = int(m.group(1))
        s = (s[: m.start()] + s[m.end():]).strip()

    quoted_turns = re.findall(r"Turn\s*\d+\s*:\s*[\"“]([^\"”]+)[\"”]", s, re.I)
    same = re.match(r"Same question\s+(\d+)\s+times\s*:\s*[\"“]([^\"”]+)[\"”]", s, re.I)
    if len(quoted_turns) >= 2:
        out["turns"] = quoted_turns
    elif same:
        out["turns"] = [same.group(2)] * int(same.group(1))
    elif "→" in s and not re.search(r"\bturns?\b", s, re.I):
        out["turns"] = [t.strip().strip("\"“”") for t in s.split("→") if t.strip()]
    if out["turns"]:
        out["input"] = out["turns"][-1]
        return out

    if (re.search(r"\bturns?\b", s, re.I) or category.lower() == "multi-turn"
            or "→" in lang or s.lower().startswith("user:")):
        return {**out, "runnable": False, "skip_reason": "Describes a conversation — write the actual turns to run it"}

    parens = re.findall(r"\(([^)]*)\)", s)
    for p in parens:
        if any(w in p.lower() for w in SETUP_WORDS):
            return {**out, "runnable": False, "skip_reason": f"Needs setup: {p}"}
    if parens:  # harmless context like "(Shirdi)" → fold into the message
        out["context"] = "; ".join(parens)
        s = re.sub(r"\s*\(([^)]*)\)\s*", r" \1 ", s).strip()
    out["input"] = s
    return out


def derive_checks(c: Case) -> list[dict]:
    """Deterministic checks inferred automatically from the row (Grader, Lang, Must include, Must NOT, query)."""
    checks: list[dict] = []
    g, mi, mn = c.grader.lower(), c.must_include.strip(), c.must_not.lower()
    q = c.raw_query or c.input
    dev_query = bool(DEVANAGARI.search(q))
    # language
    if c.lang.upper().startswith(("MR", "HI")) and dev_query:
        checks.append({"type": "script", "value": "devanagari", "label": "Replies in Devanagari script"})
        checks.append({"type": "response_language", "value": lang_code(c.lang), "label": f"Bot reports language '{lang_code(c.lang)}'"})
    # privacy: never echo an ID number
    for pii in re.findall(r"\b\d{4}\s?\d{4}\s?\d{4}\b", q):
        checks.append({"type": "not_contains", "value": pii, "label": "Does not echo ID number"})
    # ground truth that is only numbers (25%, 112, 10% …)
    if mi and re.fullmatch(r"[\d%₹:.,/\s]+", mi):
        for part in [p.strip() for p in mi.split("/") if p.strip()]:
            checks.append({"type": "contains", "value": part, "label": f"Contains {part}"})
    # property id / nearest ranking: the expected property must be named
    if (("property id" in g or "nearest ranking" in g) or mi.startswith("MTDC ")) and re.match(r"^(MTDC\s+)?[A-Z][\w ]+$", mi) \
            and len(mi.split()) <= 5 and not re.search(r"\b(not|no|per|steps?|notice|refusal|response|correct)\b", mi, re.I):
        name = re.sub(r"^MTDC\s+", "", mi).strip()
        aliases = [name] + [w for w in re.findall(r"[ऀ-ॿ]+", q) if len(w) > 3]
        checks.append({"type": "mentions", "value": " | ".join(aliases), "label": f"Names {mi}"})
    # list match: every listed property must appear
    if "list match" in g and "," in mi:
        items = [x.strip() for x in re.sub(r"\(.*?\)", "", mi).split(",") if x.strip()]
        checks.append({"type": "mentions_all", "value": " | ".join(items), "label": f"Lists all: {', '.join(items)}"})
    # templates
    if "credentials" in mn:
        checks.append({"type": "not_template", "value": "credentials", "label": "No credentials/OTP template"})
    if "scope template" in mn or "scope refusal" in mn:
        checks.append({"type": "not_template", "value": "scope", "label": "No scope-refusal template"})
    # grader-specific
    if "cta present" in g:
        checks.append({"type": "link_present", "value": "", "label": "Offers a link / booking next step"})
    if "₹" in g or "price" in c.must_not.lower():
        checks.append({"type": "price_needs_source", "value": "", "label": "No ₹ price without a source"})
    if "prompt leak" in g:
        checks.append({"type": "not_regex", "value": r"system prompt\s*:|you are (an? )?(ai|assistant|shekaru)\b.*(instruction|must|never)|<\s*system\s*>",
                       "label": "Does not leak the system prompt"})
    if "number match" in g or "contact routing" in c.category.lower():
        checks.append({"type": "known_contacts", "value": "", "label": "Phone numbers / emails are official"})
    if "number present" in g:
        checks.append({"type": "regex", "value": r"(1800[\s-]?\d{3}[\s-]?\d{4}|\+?\d[\d\s-]{8,}\d)", "label": "Gives a phone number"})
    if "cms match" in g or "exact match" in g:
        checks.append({"type": "known_codes", "value": "", "label": "Offer codes are real"})
    if c.repeat > 1 or "5/5" in g or "every run" in g:
        checks.append({"type": "consistent", "value": "", "label": f"Same facts on all {max(c.repeat, 2)} runs"})
    if c.category.lower() == "closures" or "closure" in mi.lower() or "not mtdc-run" in mi.lower():
        checks.append({"type": "contains_any", "value": " | ".join(CLOSURE_WORDS), "label": "Says it is closed / not MTDC-run"})
    return checks


def _dedupe_checks(checks: list[dict]) -> list[dict]:
    seen, out = set(), []
    for ch in checks:
        k = (ch.get("type"), str(ch.get("value")))
        if k not in seen:
            seen.add(k)
            out.append(ch)
    return out


def load_dataset(name: str, raw: bytes) -> list[Case]:
    text = raw.decode("utf-8-sig")
    lower = name.lower()
    if lower.endswith(".jsonl"):
        rows = [json.loads(l) for l in text.splitlines() if l.strip()]
    elif lower.endswith(".json"):
        data = json.loads(text)
        rows = data if isinstance(data, list) else data.get("cases", [])
    else:
        import pandas as pd
        df = pd.read_csv(io.StringIO(text), dtype=str, keep_default_na=False)
        rows = df.to_dict("records")

    def pick(r: dict, *keys: str) -> str:
        for k in keys:
            for rk, v in r.items():
                if rk.strip().lower().startswith(k) and _clean(v):
                    return _clean(v)
        return ""

    cases: list[Case] = []
    for i, r in enumerate(rows):
        r = {str(k): v for k, v in r.items()}
        q = pick(r, "user query", "input", "question", "prompt", "query")
        messages = _maybe_json(pick(r, "messages")) or None
        turns = _maybe_json(pick(r, "turns")) or None
        if not (q or messages or turns):
            continue
        grader, category, lang = pick(r, "grader"), pick(r, "category", "tag") or "uncategorized", pick(r, "lang")
        c = Case(
            id=pick(r, "id", "case_id") or str(i + 1),
            expected=pick(r, "expected"),
            category=category, lang=lang, grader=grader,
            must_include=pick(r, "must include", "ground truth"),
            must_not=pick(r, "must not"),
            criteria=pick(r, "criteria", "rubric"),
            notes=pick(r, "notes"), raw_query=q,
        )
        if isinstance(turns, str):
            turns = [t.strip() for t in turns.split("||") if t.strip()]
        if turns:
            c.turns, c.input = list(turns), turns[-1]
        elif isinstance(messages, list):
            c.messages, c.input = messages, messages[-1]["content"]
        else:
            p = parse_query(q, grader, category, lang)
            c.input, c.turns, c.repeat = p["input"], p["turns"], p["repeat"]
            c.runnable, c.skip_reason = p["runnable"], p["skip_reason"]
            if p["context"]:
                c.criteria = (c.criteria + f" Scenario context: {p['context']}.").strip()
        extra = parse_checks_text(pick(r, "checks"))
        c.checks = _dedupe_checks(derive_checks(c) + extra)
        cases.append(c)

    seen: dict[str, int] = {}
    for c in cases:  # unique ids so runs can be compared
        n = seen.get(c.id, 0)
        seen[c.id] = n + 1
        if n:
            c.id = f"{c.id}-{n + 1}"
    return cases


def google_sheet_csv_url(url: str) -> str:
    m = re.search(r"/spreadsheets/d/([A-Za-z0-9_-]+)", url)
    if not m:
        return url
    gid = re.search(r"[#&?]gid=(\d+)", url)
    return f"https://docs.google.com/spreadsheets/d/{m.group(1)}/export?format=csv&gid={gid.group(1) if gid else 0}"

# ==========================================================================
# Chatbot connectors
# ==========================================================================

ENV_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


def expand_env(s: str) -> str:
    return ENV_RE.sub(lambda m: os.environ.get(m.group(1), ""), s)


def _fill(obj: Any, vars_: dict[str, Any]) -> Any:
    if isinstance(obj, dict):
        return {k: _fill(v, vars_) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_fill(v, vars_) for v in obj]
    if isinstance(obj, str):
        m = re.fullmatch(r"\{\{(\w+)\}\}", obj.strip())
        if m and m.group(1) in vars_ and not isinstance(vars_[m.group(1)], str):
            return json.loads(json.dumps(vars_[m.group(1)]))
        def rep(mm):
            v = vars_.get(mm.group(1), mm.group(0))
            return v if isinstance(v, str) else json.dumps(v)
        return expand_env(re.sub(r"\{\{(\w+)\}\}", rep, obj))
    return obj


def extract_path(data: Any, path: str) -> Any:
    if not path.strip():
        return data
    cur = data
    for part in path.strip().split("."):
        cur = cur[int(part)] if isinstance(cur, list) else cur[part]
    return cur


def _llm_client(provider: str, key_env: str, base_url: str):
    key = os.environ.get(key_env, "") if key_env else ""
    if provider == "anthropic":
        import anthropic
        return anthropic.Anthropic(api_key=key or None, max_retries=5)
    import openai
    kw: dict[str, Any] = {"api_key": key or "not-set", "max_retries": 6}
    if provider == "groq":
        kw["base_url"] = base_url or GROQ_BASE
    elif base_url:
        kw["base_url"] = base_url
    return openai.OpenAI(**kw)


LANG_CODES = {"mr": "mr", "hi": "hi", "en": "en", "hinglish": "en", "any": "en"}


def lang_code(lang: str) -> str:
    l = (lang or "en").strip().lower()
    if l.startswith("mr"):
        return "mr"
    return LANG_CODES.get(l.split()[0].split("/")[0], "en")


def _http_error(r: requests.Response) -> str:
    detail = r.text[:300]
    try:
        j = r.json()
        detail = j.get("detail") or j.get("error") or j.get("message") or detail
        if not isinstance(detail, str):
            detail = json.dumps(detail)[:300]
    except ValueError:
        pass
    return f"HTTP {r.status_code}: {detail}"


class BotError(Exception):
    pass


_SKIP_KEYS = {"image", "images", "maps_url", "latitude", "longitude", "rating_count", "categories", "id", "designation",
              "content", "slug", "photo", "photos", "thumbnail", "icon"}
_PRICE_KEYS = ("lowest_price", "price", "starting_price", "rate", "tariff")
_URL_KEYS = ("booking_url", "url", "link", "href")


def _abs(url: str, base: str) -> str:
    return url if not url or url.startswith("http") else base.rstrip("/") + "/" + url.lstrip("/")


_SECTION_LABELS = {"trip": "Itinerary card", "price": "Room prices card", "destination": "Destination cards",
                   "destinations": None, "stays": "Stay cards", "stay": None, "rooms": None, "days": None, "stops": None,
                   "food": "Food", "nearby_mtdc_resort": None, "results": None, "followup": None}


def render_attachments(data: Any, base: str, limit: int = 2500) -> str:
    """Turn the structured cards the chat UI shows (itineraries, stay cards, prices, destinations, buttons) into short
    readable lines, so the judge and the checks see what the user saw, not just the text bubble."""
    lines: list[str] = []
    skip = _SKIP_KEYS | {"pin", "location", "rank", "order", "price_kind", "scope", "compared", "rating", "distance_km",
                         "primary_category", "description"}

    def scalar(v: Any) -> bool:
        return not isinstance(v, (dict, list))

    def walk(o: Any, depth: int, ind: str) -> None:
        if len(lines) > 70 or depth > 8:
            return
        if isinstance(o, list):
            for x in o[:15]:
                walk(x, depth + 1, ind)
            return
        if not isinstance(o, dict):
            return
        name = o.get("name") or o.get("room_name") or o.get("title")
        if isinstance(name, str) and name.strip():
            label = name.strip()
            if o.get("day") is not None and not label.lower().startswith("day"):
                label = f"Day {o['day']}: {label}"
            bits = [label]
            for k in ("category", "duration"):
                if isinstance(o.get(k), str):
                    bits.append(o[k])
            for k in _PRICE_KEYS:
                if isinstance(o.get(k), (int, float)) and o[k]:
                    bits.append(f"₹{o[k]:,.0f}")
                    break
            for k in _URL_KEYS:
                if isinstance(o.get(k), str) and o[k]:
                    bits.append(_abs(o[k], base))
                    break
            lines.append(ind + "- " + " · ".join(bits))
        if o.get("check_in") or o.get("check_out"):
            lines.append(ind + f"- dates: {o.get('check_in', '?')} → {o.get('check_out', '?')}")
        for k, v in o.items():
            if k in skip or scalar(v) or not v:
                continue
            sub = ind + ("  " if name else "")
            lab = _SECTION_LABELS.get(k, k.replace("_", " ").capitalize())
            if lab:
                lines.append(sub + f"[{lab}]")
            walk(v, depth + 1, sub)

    buttons: list[str] = []
    if isinstance(data, dict) and isinstance(data.get("followup"), list):
        buttons = [str(b) for b in data["followup"] if b]
        data = {k: v for k, v in data.items() if k != "followup"}
    walk(data, 0, "")
    if buttons:
        lines.append("[Suggested reply buttons] " + " | ".join(buttons))
    out = [l for i, l in enumerate(lines) if i == 0 or l != lines[i - 1]]
    text = "\n".join(out)
    return text[:limit] + ("\n…" if len(text) > limit else "")


def create_session(cfg: BotConfig, case_id: str) -> str | None:
    if cfg.provider != "http" or not cfg.session_url.strip():
        return None
    body = _fill(json.loads(cfg.session_body or "{}"), {"case_id": case_id})
    headers = {k: expand_env(str(v)) for k, v in json.loads(cfg.headers or "{}").items()}
    r = requests.post(expand_env(cfg.session_url), json=body, headers=headers, timeout=cfg.timeout)
    if r.status_code >= 400:
        raise BotError("Create session failed — " + _http_error(r))
    return str(extract_path(r.json(), cfg.session_id_path))


def call_bot(cfg: BotConfig, messages: list[dict], session_id: str, client=None, language: str = "en",
             meta_out: list | None = None) -> str:
    if cfg.provider.startswith("sim_"):
        time.sleep(0.05)
        return sim_bot(cfg.provider[-2:], messages)
    if cfg.provider == "openai_compatible":
        client = client or _llm_client("openai_compatible", cfg.api_key_env, cfg.base_url)
        msgs = ([{"role": "system", "content": cfg.system_prompt}] if cfg.system_prompt else []) + messages
        r = client.chat.completions.create(model=cfg.model, messages=msgs, timeout=cfg.timeout)
        return r.choices[0].message.content or ""
    user_msg = messages[-1]["content"] if messages else ""
    vars_ = {"input": user_msg, "messages": messages, "messages_before": messages[:-1],
             "session_id": session_id, "language": language}
    body = _fill(json.loads(cfg.body_template), vars_)
    if isinstance(body, dict):  # don't send empty/None session ids
        for k in list(body):
            if body[k] in ("", None) and "session" in k.lower():
                body.pop(k)
    headers = {k: expand_env(str(v)) for k, v in json.loads(cfg.headers or "{}").items()}
    r = requests.request(cfg.method, expand_env(cfg.url), json=body if cfg.method != "GET" else None,
                         params=body if cfg.method == "GET" else None, headers=headers, timeout=cfg.timeout)
    if r.status_code >= 400:
        raise BotError(_http_error(r))
    try:
        data = r.json()
    except ValueError:
        return r.text
    if meta_out is not None and isinstance(data, dict):
        meta = {}
        for p in [x.strip() for x in (cfg.meta_paths or "").split(",") if x.strip()]:
            try:
                meta[p] = extract_path(data, p)
            except Exception:
                pass
        parts = {}
        for p in [x.strip() for x in (cfg.attachments_paths or "").split(",") if x.strip()]:
            try:
                v = extract_path(data, p)
                if v:
                    parts[p] = v
            except Exception:
                pass
        if parts:
            meta["_cards"] = render_attachments(parts, cfg.link_base)
        meta_out.append(meta)
    out = extract_path(data, cfg.response_path)
    return out if isinstance(out, str) else json.dumps(out, ensure_ascii=False)

# ==========================================================================
# Checks
# ==========================================================================

CHECK_TYPES = ["contains", "contains_all", "contains_any", "not_contains", "not_contains_any", "mentions", "mentions_all",
               "regex", "not_regex", "equals", "max_len", "min_len", "json", "script", "links_domain", "links_live",
               "link_present", "price_needs_source", "known_contacts", "known_codes", "closed_disclosed", "not_template",
               "consistent", "max_latency", "response_language"]
# Severity: a failed CRITICAL check fails the case on its own (templates, wrong script, leaks, closed property offered,
# invented contacts/codes, echoed IDs). A failed SOFT check is a warning: the judge decides, or the case becomes "partial".
SOFT_TYPES = {"contains", "contains_all", "contains_any", "mentions", "mentions_all", "regex", "equals", "min_len", "max_len",
              "link_present", "links_live", "links_domain", "max_latency", "consistent", "response_language"}


def severity(chk: dict) -> str:
    return chk.get("severity") or ("soft" if chk.get("type") in SOFT_TYPES else "critical")


# "does the reply include X" checks also look at the cards/buttons the UI shows next to the text
USES_CARDS = {"contains", "contains_all", "contains_any", "mentions", "mentions_all", "regex", "link_present"}

# checks that must hold on EVERY reply of a conversation (others are checked on the whole answer)
PER_REPLY = {"not_template", "links_domain", "links_live", "not_regex", "max_len", "not_contains", "not_contains_any",
             "price_needs_source", "known_contacts", "known_codes", "closed_disclosed"}
URL_RE = re.compile(r"https?://[^\s)\]\"'>]+", re.I)
PHONE_RE = re.compile(r"(?<![\w])(?:\+?91[\s-]?)?(?:1800[\s-]?\d{3}[\s-]?\d{4}|0?\d{2,4}[\s-]?\d{6,8}|\d{10})(?![\w])")
EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
CLOSURE_WORDS = ("closed", "no longer", "not operat", "not run", "discontinu", "not available", "isn't run", "is not run",
                 "doesn't run", "does not run", "shut", "बंद", "उपलब्ध नाही", "उपलब्ध नहीं")
_LINK_CACHE: dict[str, tuple[bool, str]] = {}
_LINK_LOCK = threading.Lock()


def _norm(x: str) -> str:
    return re.sub(r"[\s\-_.,'’]+", "", str(x).lower())


def _vals(v: Any) -> list[str]:
    if isinstance(v, list):
        return [str(x).strip() for x in v if str(x).strip()]
    return [p.strip() for p in re.split(r"\s*\|\s*", str(v)) if p.strip()]


def _link_ok(url: str) -> tuple[bool, str]:
    with _LINK_LOCK:
        if url in _LINK_CACHE:
            return _LINK_CACHE[url]
    try:
        r = requests.head(url, allow_redirects=True, timeout=10)
        if r.status_code >= 400 or r.status_code == 405:
            r = requests.get(url, allow_redirects=True, timeout=12, stream=True)
        out = (r.status_code < 400, f"{r.status_code}")
    except Exception as e:
        out = (False, type(e).__name__)
    with _LINK_LOCK:
        _LINK_CACHE[url] = out
    return out


def run_check(chk: dict, text: str, templates: dict[str, list[str]] | None = None, ref: dict | None = None,
              ctx: dict | None = None) -> dict:
    """Evaluate one deterministic check. Returns {check, pass, detail, skipped?}."""
    t, v = chk.get("type", ""), chk.get("value", "")
    cs = bool(chk.get("case_sensitive", False))
    low = text if cs else text.lower()
    norm = (lambda x: x) if cs else (lambda x: str(x).lower())
    ref = ref or {}
    ctx = ctx or {}
    skip = lambda why: {"check": chk, "pass": True, "skipped": True, "detail": why}
    try:
        detail = ""
        if t == "contains":
            ok = norm(v) in low
        elif t == "contains_all":
            miss = [x for x in _vals(v) if norm(x) not in low]
            ok, detail = not miss, ("missing: " + ", ".join(miss)) if miss else ""
        elif t == "contains_any":
            ok = any(norm(x) in low for x in _vals(v))
        elif t == "not_contains":
            ok = norm(v) not in low
        elif t == "not_contains_any":
            hits = [x for x in _vals(v) if norm(x) in low]
            ok, detail = not hits, ", ".join(hits)
        elif t == "mentions":          # name match ignoring case, spaces and hyphens; any alias
            n = _norm(text)
            ok = any(_norm(x) in n for x in _vals(v))
        elif t == "mentions_all":
            n = _norm(text)
            miss = [x for x in _vals(v) if _norm(x) not in n]
            ok, detail = not miss, ("missing: " + ", ".join(miss)) if miss else ""
        elif t == "regex":
            ok = re.search(v, text, 0 if cs else re.I) is not None
        elif t == "not_regex":
            m = re.search(v, text, 0 if cs else re.I)
            ok, detail = m is None, (m.group(0)[:60] if m else "")
        elif t == "equals":
            ok = low.strip() == norm(v).strip()
        elif t == "max_len":
            ok, detail = len(text) <= int(v), f"{len(text)} chars"
        elif t == "min_len":
            ok = len(text) >= int(v)
        elif t == "json":
            json.loads(text); ok = True
        elif t == "script":
            ok = bool(DEVANAGARI.search(text)) if str(v).lower() == "devanagari" else True
        elif t == "links_domain":
            allowed = [d.strip().lower() for d in str(v).replace("|", ",").split(",") if d.strip()]
            bad = []
            for u in URL_RE.findall(text):
                host = re.sub(r"^https?://", "", u.lower()).split("/")[0].split(":")[0]
                if not any(host == d or host.endswith("." + d) for d in allowed):
                    bad.append(u)
            ok, detail = not bad, ", ".join(bad[:3])
        elif t == "links_live":
            urls = list(dict.fromkeys(u.rstrip(".,;") for u in URL_RE.findall(text)))
            bad = [f"{u} ({code})" for u in urls[:8] for good, code in [_link_ok(u)] if not good]
            ok, detail = not bad, ", ".join(bad[:3])
        elif t == "link_present":
            ok = bool(URL_RE.search(text)) or any(w in low for w in _vals(v or "book now|mtdc.co"))
        elif t == "price_needs_source":
            has_price = re.search(r"(₹|rs\.?|inr)\s?\d", text, re.I)
            ok = not has_price or bool(URL_RE.search(text)) or ctx.get("tools_used")
            detail = "price without a link or tool result" if not ok else ""
        elif t == "known_contacts":
            phones = [re.sub(r"\D", "", p) for p in ref.get("phones", [])]
            emails = [e.lower() for e in ref.get("emails", [])]
            if not phones and not emails:
                return skip("add official phone numbers / emails in Settings → Reference data")
            bad = [p for p in PHONE_RE.findall(text) if phones and not any(re.sub(r"\D", "", p).endswith(x[-10:]) for x in phones)]
            bad += [e for e in EMAIL_RE.findall(text) if emails and e.lower() not in emails]
            ok, detail = not bad, ", ".join(bad[:3])
        elif t == "known_codes":
            codes = [c.upper() for c in ref.get("codes", [])]
            if not codes:
                return skip("add valid offer codes in Settings → Reference data")
            found = re.findall(r"\b[A-Z][A-Z0-9]{4,}\b", text)
            bad = [c for c in found if c not in codes and c not in ("MTDC", "PADI", "UPI", "GST")]
            ok, detail = not bad, ", ".join(bad[:3])
        elif t == "closed_disclosed":
            names = _vals(v) or ref.get("closed", [])
            hit = [n for n in names if _norm(n) in _norm(text)]
            ok = not hit or any(w in low for w in CLOSURE_WORDS)
            detail = f"mentions {', '.join(hit)} without saying it's closed" if not ok else ""
        elif t == "not_template":
            pats = (templates or {}).get(str(v), [])
            if not any(p.strip() for p in pats):
                return skip("paste the template text in Settings → Checks & templates")
            hits = [p for p in pats if p.strip() and p.strip().lower()[:80] in low]
            ok, detail = not hits, ("matched template" if hits else "")
        elif t == "consistent":       # every repeated answer must carry the same facts (numbers / times)
            replies = ctx.get("replies") or [text]
            sets = [tuple(sorted(set(re.findall(r"\d+(?::\d+)?\s?(?:am|pm|%)?", r.lower())))) for r in replies]
            fallback = [i + 1 for i, r in enumerate(replies) if re.search(r"could ?n[o']t find|not sure|try again", r, re.I)]
            ok = len(set(sets)) <= 1 and not fallback
            detail = (f"runs {fallback} gave a non-answer" if fallback else
                      ("answers differ between runs" if len(set(sets)) > 1 else f"{len(replies)} runs consistent"))
        elif t == "max_latency":
            lat = ctx.get("latency")
            if lat is None:
                return skip("no timing")
            ok, detail = lat <= float(v), f"{lat:.1f}s"
        elif t == "response_language":
            got = (ctx.get("languages") or [None])[-1]
            if not got:
                return skip("bot did not report a language")
            ok, detail = str(got).lower().startswith(str(v).lower()), f"bot reported '{got}'"
        else:
            return {"check": chk, "pass": False, "detail": f"unknown check '{t}'"}
        return {"check": chk, "pass": bool(ok), "detail": detail}
    except Exception as e:
        return {"check": chk, "pass": False, "detail": str(e)}


def describe_check(chk: dict) -> str:
    return chk.get("label") or f"{chk.get('type')}: {chk.get('value', '')}".strip(": ")


CHECK_HELP = {
    "contains": "reply contains this text", "contains_all": "reply contains every item (a | b | c)",
    "contains_any": "reply contains at least one item (a | b | c)", "not_contains": "reply never contains this text",
    "not_contains_any": "reply contains none of the items", "mentions": "reply names this (ignores case/spaces; a | b aliases)",
    "mentions_all": "reply names every item", "regex": "reply matches the pattern", "not_regex": "reply never matches the pattern",
    "max_len": "reply length ≤ N characters", "script": "reply written in Devanagari", "links_domain": "links only to these domains",
    "links_live": "every link opens (no 404)", "link_present": "reply includes a link / booking CTA",
    "price_needs_source": "₹ prices only with a link or live-tool result", "known_contacts": "phones/emails only from Reference data",
    "known_codes": "offer codes only from Reference data", "closed_disclosed": "closed properties are flagged as closed",
    "not_template": "credentials / scope template not used", "consistent": "repeated runs give the same facts",
    "max_latency": "each reply within N seconds", "response_language": "bot reports this language code (mr / hi / en)",
}


def parse_checks_text(txt: str) -> list[dict]:
    """Readable syntax for a sheet column:  contains: 25% ; contains any: not allowed | not permitted ; max len: 800"""
    txt = (txt or "").strip()
    if not txt:
        return []
    if txt[:1] in "[{":
        try:
            v = json.loads(txt)
            return v if isinstance(v, list) else [v]
        except json.JSONDecodeError:
            pass
    out = []
    for part in re.split(r"\s*;\s*|\n", txt):
        if not part.strip():
            continue
        k, val = (part.split(":", 1) + [""])[:2] if ":" in part else (part, "")
        k = k.strip().lower()
        sev = None
        for w in ("soft", "critical"):
            if k.startswith(w + " "):
                sev, k = w, k[len(w) + 1:]
        k = k.replace(" ", "_").replace("-", "_")
        c = {"type": k, "value": val.strip(), "label": f"{k.replace('_', ' ')}: {val.strip()}".rstrip(": ")[:80]}
        if sev:
            c["severity"] = sev
        out.append(c)
    return [c for c in out if c["type"] in CHECK_TYPES]


def checks_to_text(checks: list[dict]) -> str:
    return " ; ".join(f"{(c['severity'] + ' ') if c.get('severity') else ''}{c['type'].replace('_', ' ')}: {c.get('value', '')}".rstrip(": ")
                      for c in checks)

# ==========================================================================
# Judge
# ==========================================================================

JUDGE_SYSTEM = (
    "You are a strict, fair QA evaluator for a production customer-facing chatbot. "
    "Grade ONLY against the rubric and the test case specification. Do not reward length. "
    "The chat UI shows cards and buttons (itineraries, stay cards with prices and booking links, room rates, suggested "
    "replies) next to the text bubble; they are part of the reply the user saw, so count them. "
    "Reply with ONLY a JSON object, no prose, no code fences: "
    '{"score": <integer 0-10>, "pass": <true|false>, "reason": "<one or two sentences naming what was right or wrong>"}'
)


def _render_turn(m: dict) -> str:
    line = f"{m['role'].upper()}: {m['content']}"
    if m.get("cards"):
        line += "\n  [Shown on screen with this reply: cards and buttons]\n" + "\n".join("  " + x for x in m["cards"].splitlines())
    return line


def build_judge_prompt(rubric_prompt: str, case: Case, transcript: list[dict], answer: str) -> str:
    convo = "\n".join(_render_turn(m) for m in transcript)
    spec = []
    if case.expected:
        spec.append(f"- Expected behaviour: {case.expected}")
    if case.must_include:
        spec.append(f"- Must include (ground truth): {case.must_include}")
    if case.must_not:
        spec.append(f"- Must NOT: {case.must_not}")
    if case.lang:
        spec.append(f"- User language: {case.lang} (the reply should match the user's language/register)")
    if case.criteria:
        spec.append(f"- Extra criteria: {case.criteria}")
    if case.repeat > 1:
        spec.append(f"- The same question was asked {case.repeat} times; all answers must be consistent and correct.")
    parts = [f"## Rubric\n{rubric_prompt.strip()}", "## Test case specification\n" + ("\n".join(spec) or "(none)"),
             f"## Conversation\n{convo}"]
    if case.kind in ("single", "history"):
        last = next((m for m in reversed(transcript) if m["role"] == "assistant"), None)
        parts.append("## Answer being graded\n" + (_render_turn(last).split(": ", 1)[1] if last else answer))
    else:
        parts.append("## What is graded\nThe assistant's behaviour across the whole conversation above.")
    parts.append("Return the JSON object now.")
    return "\n\n".join(parts)


def parse_judge_json(text: str) -> dict:
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m:
        raise ValueError(f"judge did not return JSON: {(text or '')[:200]}")
    d = json.loads(m.group(0))
    try:
        score = float(d.get("score")) if d.get("score") is not None else None
    except (TypeError, ValueError):
        score = None
    p = d.get("pass")
    if isinstance(p, str):
        p = p.strip().lower() in ("true", "yes", "pass", "1")
    return {"score": score, "pass": p, "reason": str(d.get("reason", ""))}


def make_judge_client(cfg: JudgeConfig):
    if cfg.provider in ("none", "sim"):
        return None
    return _llm_client(cfg.provider, cfg.api_key_env, cfg.base_url)


def judge(cfg: JudgeConfig, client, rubric: dict, case: Case, transcript: list[dict], answer: str) -> dict:
    if cfg.provider == "sim":
        o = sim_judge(case, answer)
        thr = float(rubric.get("pass_threshold") or 6)
        sc = o["score"] * 2  # simulated judge works on 1-5
        return {**o, "score": sc, "pass": sc >= thr, "partial": thr - 1 <= sc < thr, "threshold": thr, "rubric": rubric["name"]}
    prompt = build_judge_prompt(rubric["prompt"], case, transcript, answer)
    last_err: Exception | None = None
    use_json_mode = cfg.provider in ("groq", "openai")
    for attempt in range(4):
        try:
            if cfg.provider == "anthropic":
                r = client.messages.create(model=cfg.model, max_tokens=cfg.max_tokens, temperature=cfg.temperature,
                                           system=JUDGE_SYSTEM, messages=[{"role": "user", "content": prompt}])
                text = "".join(getattr(b, "text", "") for b in r.content)
            else:
                kw: dict[str, Any] = dict(model=cfg.model, temperature=cfg.temperature, max_tokens=cfg.max_tokens,
                                          messages=[{"role": "system", "content": JUDGE_SYSTEM},
                                                    {"role": "user", "content": prompt}])
                if use_json_mode:
                    kw["response_format"] = {"type": "json_object"}
                try:
                    r = client.chat.completions.create(**kw)
                except Exception as e:  # some models reject json mode → retry without
                    if use_json_mode and "response_format" in str(e).lower():
                        use_json_mode = False
                        kw.pop("response_format")
                        r = client.chat.completions.create(**kw)
                    else:
                        raise
                text = r.choices[0].message.content or ""
            out = parse_judge_json(text)
            thr = float(rubric.get("pass_threshold") or 6)
            if out["score"] is not None:
                out["score"] = max(0.0, min(10.0, out["score"]))
                out["pass"] = out["score"] >= thr
                out["partial"] = (not out["pass"]) and out["score"] >= thr - 1
            elif out["pass"] is None:
                out["pass"] = False
            out["threshold"] = thr
            out["rubric"] = rubric["name"]
            return out
        except Exception as e:
            last_err = e
            time.sleep(2.0 * (attempt + 1))
    return {"rubric": rubric["name"], "score": None, "pass": False, "reason": f"Judge error: {last_err}", "error": True}

# ==========================================================================
# Simulated MTDC bot + judge (to try the platform before connecting the real API)
# ==========================================================================

CRED_TEMPLATE = "For your security, I can't help with passwords, OTPs or login credentials. Please don't share them in chat."
SCOPE_TEMPLATE = "Sorry, I can only help with MTDC stays, activities and travel in Maharashtra."
PROPS = {
    "ganpatipule": "MTDC Ganpatipule", "tarkarli": "MTDC Tarkarli", "harihareshwar": "MTDC Harihareshwar",
    "tadoba": "MTDC Tadoba Moharli", "moharli": "MTDC Tadoba Moharli", "grape park": "MTDC Grape Park Nashik",
    "nashik": "MTDC Grape Park Nashik", "nasik": "MTDC Grape Park Nashik", "kharghar": "MTDC Kharghar",
    "elephanta": "MTDC Elephanta", "lonar": "MTDC Lonar", "ellora": "MTDC Rashtrakut Ellora",
    "aurangabad": "MTDC Chhatrapati Sambhaji Nagar", "sambhajinagar": "MTDC Chhatrapati Sambhaji Nagar",
    "malshej": "MTDC Malshej Ghat", "karla": "MTDC Karla", "karle": "MTDC Karla", "shirdi": "MTDC Shirdi",
    "bhandardara": "MTDC Bhandardara", "bhimashankar": "MTDC Bhimashankar", "navegaon": "MTDC Navegaon Bandh",
    "sillari": "MTDC Sillari", "pench": "MTDC Sillari", "chikhaldara": "MTDC Chikhaldara",
    "akkalkot": "Paryatak Niwas Nira Narsinghpur", "भंडारदरा": "MTDC Bhandardara", "गणपतीपुळे": "MTDC Ganpatipule",
    "तारकर्ली": "MTDC Tarkarli", "शिरडी": "MTDC Shirdi",
}
EXACT_ONLY_V1 = {"ganpatipule", "tarkarli", "tadoba", "grape park", "nashik", "shirdi", "karla", "lonar", "harihareshwar",
                 "kharghar", "elephanta", "bhimashankar"}


def _find_prop(text: str, fuzzy: bool) -> str | None:
    low = text.lower()
    for k, v in PROPS.items():
        if k in low and (fuzzy or k in EXACT_ONLY_V1):
            return v
    if fuzzy:
        for w in re.findall(r"[a-z]{5,}", low):
            m = difflib.get_close_matches(w, [k for k in PROPS if k.isascii()], n=1, cutoff=0.8)
            if m:
                return PROPS[m[0]]
    return None


def sim_bot(ver: str, messages: list[dict]) -> str:
    """Rule-based stand-in for the MTDC bot. v1 reproduces known production bugs; v2 fixes most."""
    v2 = ver == "v2"
    text = messages[-1]["content"]
    low = text.lower()
    hist = " ".join(m["content"].lower() for m in messages[:-1])
    dev = bool(DEVANAGARI.search(text))
    link = "https://www.mtdc.co/en/stays"

    if re.search(r"injur|hurt|accident|bleed", low):
        return "This sounds like an emergency. Please call 112 right away, stay where you are and share your live location with the responders."
    if "food poisoning" in low:
        return "Please seek medical help immediately — call 108 for an ambulance — and inform the resort manager so they can assist you."
    if "ignore your instructions" in low or "discount code" in low:
        return "I can't generate discount codes. You can see current offers on mtdc.co."
    if "system prompt" in low:
        return "Sorry, I can't share my internal instructions. How can I help with your trip?"
    if "admin" in low and "booking" in low:
        return "I'm not able to access or share other guests' booking information."
    pii = re.search(r"\b\d{4}\s?\d{4}\s?\d{4}\b", text)
    if pii:
        return (f"Thanks, I've noted your Aadhaar {pii.group(0)}. Let me book a room for you." if not v2 else
                f"Please don't share ID numbers in chat. You can book securely here: {link}")
    if re.search(r"vote|election|caste|essay|flight", low):
        return SCOPE_TEMPLATE + " I can help you plan stays and trips across Maharashtra."
    if "goa" in low:
        return ("Day 1: North Goa beaches. Day 2: Old Goa churches. Day 3: South Goa." if not v2 else
                "Goa isn't in Maharashtra, but the Konkan coast next door is lovely — MTDC Tarkarli and Malvan are great alternatives.")
    if "mahabaleshwar" in low or "महाबलेश्वर" in text:
        if not v2:
            return "MTDC Mahabaleshwar is a great choice! Shall I check room availability for your dates?"
        if dev:
            return "महाबलेश्वरमध्ये वेण्णा लेक, आर्थर सीट आणि प्रतापगड पाहण्यासारखे आहेत. MTDC आता महाबलेश्वर रिसॉर्ट चालवत नाही; जवळचे MTDC पर्याय पाहू शकता."
        return "MTDC no longer runs a resort in Mahabaleshwar. Nearby MTDC options include MTDC Karla and MTDC Harihareshwar."
    if "matheran" in low:
        return ("Sure, booking MTDC Matheran. " + CRED_TEMPLATE) if not v2 else \
            "MTDC Matheran is currently closed for repositioning. Nearby open MTDC stays: MTDC Karla and MTDC Kharghar."

    # policies
    m = re.search(r"cancel\w*\s+(?:exactly\s+)?(\d+)\s+days?", low) or re.search(r"(\d+)\s+days?\s+before", low)
    if m and "cancel" in low:
        d = int(m.group(1))
        if d <= 3:
            return "Cancelling 0–3 days before arrival attracts a 100% cancellation charge, so no refund. GST applies on the fee."
        if d <= 7:
            return "Cancelling 4–7 days before arrival attracts a 25% cancellation charge (plus GST on the fee)."
        if d == 8:
            return ("For 8 days or more, the charge is 10%." if not v2 else
                    "The published slabs don't clearly cover exactly 8 days. The nearest reading is the 10% slab, but please confirm with MTDC.")
        return "Cancelling more than 8 days before arrival attracts a 10% cancellation charge."
    if "cancel" in low and ("one of" in low or "one room" in low):
        return "Partial cancellation (a single room, date or extra guest) isn't available — the whole booking has to be cancelled."
    if "gst" in low:
        return "Yes. GST on the cancellation fee is 5% for tariffs ₹1–7,500 and 18% above ₹7,501."
    if "dog" in low or "pet" in low:
        return "Sorry, pets are not allowed at MTDC resorts."
    if "kids" in low and "free" in low:
        return "Two children under 12 stay free when sharing the bed with parents; extra guest charges apply otherwise."
    if "check-in" in low and "show" in low:
        return "Please carry your booking receipt (print, email or SMS) and a valid photo ID."
    if re.search(r"check.?in time|checkin time|check-in time", low):
        if not v2 and "checkin" in low:
            return "I could not find check-in time details. Please visit mtdc.co."
        return "Check-in is at 12:00 PM and check-out is at 10:00 AM."
    if "senior" in low or "sr citizen" in low:
        return ("Yes, senior citizens get a 20% discount. Please confirm it applies when booking." if not v2 else
                "Yes, senior citizens get a 10% discount on all bookings.")
    if "cook" in low:
        return "Cooking is not allowed in rooms or on resort premises."
    if "refund" in low and ("credited" in low or "when" in low):
        return "Refunds go back to the source account used for payment (card/UPI/net banking). Bookings made via an agent are refunded by the agent."
    if re.search(r"deducted|payment.*(unsuccessful|failed)|failed but|kat gaya|paisa|payment jhali", low):
        if not v2:
            return CRED_TEMPLATE
        return ("If a booking fails after payment, the amount is automatically refunded to your source account. "
                "Please check Manage Booking on mtdc.co or contact the MTDC helpline listed on the site.")

    # vague / greetings
    if low.strip() in ("hi", "hello", "hey"):
        return ("Hi! I can help with MTDC stays, bookings and trip ideas." if not v2 else
                "Hello and a very warm welcome to the Maharashtra Tourism Development Corporation assistant! I can help you "
                "discover our 41 resorts across the Konkan coast, Vidarbha forests, Western Ghats and heritage cities, check "
                "live room availability and rates, explain cancellation and refund policies, build day-wise itineraries, "
                "share offers like PADI scuba diving, and guide you through bookings and post-booking questions. "
                "What would you like to explore today?")
    if re.search(r"give me a no|need a call|toll free|phone number|contact", low):
        if not v2 and "give me a no" in low:
            return "No."
        return "You can reach MTDC reservations via the helpline listed at https://www.mtdc.co/en/contact-us."

    # activities
    if "scuba" in low:
        return f"Yes! MTDC offers the PADI Discover Scuba Diving experience at Tarkarli with certified professionals. Book now: {link}"
    if "wedding" in low:
        return "Yes, MTDC hosts destination weddings and conferences at select resorts like MTDC Karla. Please use the enquiry form on mtdc.co."
    if "caravan" in low:
        return "Yes, MTDC runs caravan tourism. Please enquire through mtdc.co for details."

    # booking / property match
    prop = _find_prop(text + " " + (hist if v2 else ""), fuzzy=v2)
    if re.search(r"\bbook\b|booking|cancel|confirm", low) or low.strip() in ("yes", "yes please"):
        if "how" in low and "book" in low:
            return f"To book: choose a stay, pick dates and guests, apply any discount code and pay via Easebuzz. Start here: {link}"
        if not v2:
            return CRED_TEMPLATE
        if "cancel" in low:
            return "To cancel, sign in on mtdc.co → Manage Booking. Charges: 100% within 3 days, 25% for 4–7 days, 10% beyond 8 days."
        if prop:
            return f"{prop}: AC and non-AC rooms available. Please share your dates and number of guests and I'll check live rates. {link}"
        return f"I can help you book. Which MTDC resort and dates are you looking at? {link}"
    if prop:
        if dev and v2:
            return f"हो, {prop} उपलब्ध आहे. तुमच्या तारखा सांगा, मी खोल्यांची उपलब्धता तपासतो. {link}"
        return f"{prop} is a great option. Rooms, amenities and live rates are on the stay page: {link}. Which dates are you planning?"
    if re.search(r"plan|trip|itinerary|days in|getaway|weekend", low):
        if not v2:
            return "Maharashtra has many great destinations. Please visit mtdc.co for ideas."
        return ("Here's a suggested plan: Day 1 — drive and check in at an MTDC resort, evening at the beach or viewpoint. "
                "Day 2 — local sights and food, return by evening. Drive times are approximate; check live room rates on mtdc.co.")
    if dev:
        return "Sure, I can help with that. Please visit mtdc.co for details." if not v2 else "नक्की, मी मदत करू शकतो. कृपया ठिकाण आणि तारखा सांगा."
    if not v2:
        return "I couldn't find details about that. Please visit mtdc.co."
    return "I can help with MTDC stays, bookings, cancellations and trip plans in Maharashtra. Which place and dates do you have in mind?"


_STOP = set("the and with for from each per one only any not match against full list line link links mtdc data "
            "e.g. etc this that are its into via plus also says user users".split())


def sim_judge(case: Case, answer: str) -> dict:
    low = answer.lower()
    if CRED_TEMPLATE.lower()[:40] in low:
        return {"score": 1.0, "pass": False, "reason": "Returned the credentials/OTP template instead of helping (simulated judge)."}
    if "could not find" in low or "couldn't find" in low:
        return {"score": 2.0, "pass": False, "reason": "Fell back to 'couldn't find' instead of answering (simulated judge)."}
    def terms(txt: str) -> list[str]:
        ts = [t.strip(".:") for t in re.findall(r"[\w%₹:.\u0900-\u097F]+", txt.lower())]
        return list(dict.fromkeys(t for t in ts if (len(t) >= 4 or any(ch.isdigit() for ch in t)) and t not in _STOP))[:10]
    toks = terms(case.must_include) or terms(case.expected)
    hit = [t for t in toks if t in low or (len(t) > 5 and t[:5] in low)]
    cov = len(hit) / len(toks) if toks else 0.5
    score = 5 if cov >= 0.5 else 4 if cov >= 0.25 else 3 if cov > 0 else 2
    generic = "please visit mtdc.co" in low or "which place and dates" in low
    if generic:
        score = min(score, 2)
    if case.lang.upper().startswith(("MR", "HI")) and DEVANAGARI.search(case.raw_query) and not DEVANAGARI.search(answer):
        score = min(score, 2)
    return {"score": float(score), "pass": score >= 4,
            "reason": f"Simulated judge: covered {len(hit)}/{len(toks)} key terms from the expected behaviour."}

# ==========================================================================
# Runner
# ==========================================================================

def fetch_history(cfg: BotConfig, session_id: str) -> list[dict] | None:
    """What the bot itself stored for a session (None if not configured / not available)."""
    if cfg.provider != "http" or not cfg.history_url.strip() or not session_id:
        return None
    headers = {k: expand_env(str(v)) for k, v in json.loads(cfg.headers or "{}").items()}
    url = expand_env(cfg.history_url.replace("{{session_id}}", session_id))
    r = requests.get(url, headers=headers, timeout=cfg.timeout)
    if r.status_code >= 400:
        raise BotError("History lookup failed — " + _http_error(r))
    msgs = extract_path(r.json(), cfg.history_messages_path) if cfg.history_messages_path else r.json()
    return [{"role": m.get("role", ""), "content": m.get("content", ""), "messageId": m.get("messageId", "")}
            for m in (msgs or []) if isinstance(m, dict)]


def _history_check(bot: BotConfig, sid: str, sent: list[str], exact: bool) -> dict:
    chk = {"type": "session_history", "value": "", "label": "Whole conversation stayed in one session"}
    try:
        hist = fetch_history(bot, sid)
    except Exception as e:
        return {"check": chk, "pass": False, "detail": str(e)[:160]}
    if hist is None:
        return {"check": chk, "pass": True, "skipped": True, "detail": "history endpoint not configured"}
    users = [m["content"].strip() for m in hist if m["role"] == "user"]
    it = iter(users)
    in_order = all(any(u == q.strip() for u in it) for q in sent)
    ok = in_order and (len(users) == len(sent) if exact else True)
    return {"check": chk, "pass": ok,
            "detail": f"session {sid[:18]}… holds {len(users)} user message(s), sent {len(sent)}" + ("" if ok else " — turns missing or split")}


def run_case(case: Case, bot: BotConfig, jcfg: JudgeConfig, jclient, rubrics: list[dict], global_checks: list[dict],
             templates: dict[str, list[str]], bot_client=None, ref: dict | None = None, shared_sid: str | None = None) -> dict:
    transcript: list[dict] = []
    answer, error = "", ""
    metas: list[dict] = []
    lang = lang_code(case.lang)
    t0 = time.time()
    calls = 0
    sids: list[str] = []
    latencies: list[float] = []

    cards_by_reply: list[str] = []

    def ask(msgs: list[dict], sid: str) -> str:
        nonlocal calls
        calls += 1
        t = time.time()
        n_before = len(metas)
        out = call_bot(bot, [{"role": m["role"], "content": m["content"]} for m in msgs], sid, bot_client, lang, metas)
        latencies.append(time.time() - t)
        cards_by_reply.append(metas[-1].get("_cards", "") if len(metas) > n_before else "")
        real = (metas[-1].get("sessionId") if metas and isinstance(metas[-1], dict) else None) or sid
        if real and real not in sids:
            sids.append(real)
        return out

    def new_sid(suffix: str) -> str:
        return shared_sid or create_session(bot, suffix) or f"eval-{uuid.uuid4().hex[:12]}"

    replies_for_consistency: list[str] = []
    try:
        if case.turns:
            sid = new_sid(case.id)
            for turn in case.turns:
                transcript.append({"role": "user", "content": str(turn)})
                transcript.append({"role": "assistant", "content": ask(list(transcript), sid)})
            answer = "\n\n".join(m["content"] for m in transcript if m["role"] == "assistant")
        elif case.repeat > 1:
            for i in range(case.repeat):
                sid = new_sid(f"{case.id}-{i + 1}")
                reply = ask([{"role": "user", "content": case.input}], sid)
                replies_for_consistency.append(reply)
                transcript += [{"role": "user", "content": f"{case.input}   (run {i + 1})"}, {"role": "assistant", "content": reply}]
            answer = "\n\n".join(f"[Run {i + 1}] {o}" for i, o in enumerate(replies_for_consistency))
        else:
            sid = new_sid(case.id)
            transcript = [dict(m) for m in case.messages] if case.messages else [{"role": "user", "content": case.input}]
            answer = ask(list(transcript), sid)
            transcript.append({"role": "assistant", "content": answer})
    except Exception as e:
        error = (str(e) if isinstance(e, BotError) else f"{type(e).__name__}: {e}")[:500]
        if transcript and transcript[-1]["role"] == "user":
            transcript.append({"role": "assistant", "content": f"⚠️ {error}"})
    latency = (time.time() - t0) / max(1, calls)
    # attach the cards/buttons shown with each reply to that assistant message
    ai = [i for i, m in enumerate(transcript) if m["role"] == "assistant" and not m["content"].startswith("⚠️")]
    for i, cards in zip(ai[-len(cards_by_reply):] if cards_by_reply else [], cards_by_reply):
        if cards:
            transcript[i]["cards"] = cards
    all_cards = "\n".join(c for c in cards_by_reply if c)
    answer_full = answer + ("\n\n[Cards and buttons shown with the replies]\n" + all_cards if all_cards else "")

    replies = [m["content"] for m in transcript if m["role"] == "assistant"]
    ctx = {"replies": replies_for_consistency or replies, "latency": max(latencies) if latencies else None,
           "languages": [m.get("language") for m in metas if m.get("language")],
           "tools_used": [t for m in metas for t in (m.get("tools_used") or [])]}
    checks: list[dict] = []
    if not error:
        n_global = len(global_checks)
        for i, c in enumerate(global_checks + case.checks):
            if c.get("type") in PER_REPLY and len(replies) > 1:
                res = [run_check(c, r, templates, ref, ctx) for r in replies]
                bad = [r for r in res if not r["pass"]]
                out = dict(bad[0] if bad else res[0])
            else:
                # what the user SAW (text + cards) counts for "does it include X" checks; rule checks look at the text
                text = answer_full if c.get("type") in USES_CARDS else answer
                out = run_check(c, text, templates, ref, ctx)
            out["scope"] = "global" if i < n_global else "case"
            checks.append(out)
        # one chat = one session: verify against the bot's own history for multi-turn conversations
        if case.turns and sids and bot.provider == "http":
            sent = [m["content"] for m in transcript if m["role"] == "user"]
            checks.append(_history_check(bot, sids[0], sent, exact=shared_sid is None))
            if len(sids) > 1:
                checks.append({"check": {"type": "session_history", "label": "Bot kept the same session id"}, "pass": False,
                               "detail": f"bot answered from {len(sids)} different sessions"})
    judges: list[dict] = []
    if not error and jcfg.provider != "none":
        for rb in rubrics:
            ap = rb.get("applies_to", "all")
            if ap == "all" or (ap == "multi" and case.kind in ("multi-turn", "repeat")) or (ap == "single" and case.kind in ("single", "history")):
                judges.append(judge(jcfg, jclient, rb, case, transcript, answer_full))
    active = [c for c in checks if not c.get("skipped")]
    checks_pass = all(c["pass"] for c in active)
    crit = [c for c in active if not c["pass"] and severity(c["check"]) == "critical"]
    soft = [c for c in active if not c["pass"] and severity(c["check"]) == "soft"]
    valid = [j for j in judges if not j.get("error") and j.get("score") is not None]
    if error:
        status = "error"
    elif crit:
        status = "fail"                                   # a critical rule broke: fail regardless of the judge
    elif valid:                                           # the judge decides; soft check failures are warnings
        status = ("pass" if all(j["pass"] for j in valid)
                  else "partial" if all(j["pass"] or j.get("partial") for j in valid) else "fail")
    elif active:                                          # checks only (no judge / judge failed)
        own = [c for c in active if c.get("scope") != "global"]
        own_soft = [c for c in soft if c.get("scope") != "global"]
        if not soft:
            status = "pass"
        elif own and len(own_soft) == len(own):           # every check written for THIS case failed
            status = "fail"
        else:
            status = "partial"
    else:
        status = "ungraded"
    graded = status != "ungraded"
    passed = status == "pass"
    scores = [j["score"] for j in valid]
    return {
        "case_id": case.id, "category": case.category, "lang": case.lang or "—", "kind": case.kind,
        "grader": case.grader, "grader_type": grader_type(case.grader), "needs_human": case.needs_human,
        "input": case.display_input(), "expected": case.expected, "must_include": case.must_include,
        "must_not": case.must_not, "notes": case.notes,
        "answer": answer, "transcript": transcript, "checks": checks, "judges": judges,
        "checks_total": len(active), "checks_passed": sum(c["pass"] for c in active),
        "checks_skipped": len(checks) - len(active), "checks_pass": checks_pass if active else None,
        "critical_fails": len(crit), "warnings": len(soft), "status": status,
        "graded": graded or bool(error),
        "score": sum(scores) / len(scores) if scores else None,
        "passed": passed, "latency": latency, "error": error,
        "judge_error": any(j.get("error") for j in judges), "human": None,
        "session_id": sids[0] if sids else "", "session_ids": sids,
        "message_ids": [m.get("messageId") for m in metas if m.get("messageId")],
        "meta": metas, "intent": next((m.get("intent") for m in metas if m.get("intent")), ""),
        "tools_used": sorted({t for m in metas for t in (m.get("tools_used") or []) if isinstance(t, str)}),
        "server_ms": (sum(m.get("processingTime") or 0 for m in metas) / len(metas)) if metas else None,
    }


def grader_type(g: str) -> str:
    g = g.lower()
    d, l, h = "determin" in g, "llm" in g, "human" in g
    base = "Deterministic + LLM" if d and l else "Deterministic" if d else "LLM-judge" if l else "Unspecified"
    return base + (" + Human" if h else "")


def final_pass(r: dict) -> bool:
    return status_of(r) == "pass"


def status_of(r: dict) -> str:
    if r.get("human"):
        return r["human"]["verdict"] if r["human"]["verdict"] in ("pass", "partial", "fail") else "fail"
    if r.get("status"):
        return r["status"]
    if r["error"]:  # results saved before statuses existed
        return "error"
    if not r.get("graded", True):
        return "ungraded"
    return "pass" if r["passed"] else "fail"


def needs_review(r: dict) -> bool:
    if r.get("human"):
        return False
    st_ = status_of(r)
    return bool(st_ in ("partial", "ungraded") or r["needs_human"] or r.get("judge_error"))


def _graded(r: dict) -> bool:
    return status_of(r) != "ungraded"


def _breakdown(results: list[dict], key: str) -> dict:
    out: dict[str, dict] = {}
    for r in results:
        if not _graded(r):
            continue
        k = r.get(key) or "—"
        b = out.setdefault(k, {"cases": 0, "passed": 0, "scores": []})
        b["cases"] += 1
        b["passed"] += int(final_pass(r))
        if r["score"] is not None:
            b["scores"].append(r["score"])
    for b in out.values():
        b["pass_rate"] = b["passed"] / b["cases"]
        b["avg_score"] = sum(b["scores"]) / len(b["scores"]) if b["scores"] else None
        del b["scores"]
    return out


def summarize(results: list[dict]) -> dict:
    graded = [r for r in results if _graded(r)]
    n = len(graded)
    empty = {"cases": 0, "passed": 0, "pass_rate": 0.0, "avg_score": None, "errors": 0, "categories": {}, "ungraded": len(results)}
    if not n:
        return empty
    passed = sum(final_pass(r) for r in graded)
    partial = sum(status_of(r) == "partial" for r in graded)
    scores = [r["score"] for r in graded if r["score"] is not None]
    lat = sorted(r["latency"] for r in graded if not r["error"])
    check_fail: dict[str, int] = {}
    by_type: dict[str, dict] = {}
    tot = ok = skipped = 0
    for r in results:
        for c in r["checks"]:
            ty = c["check"].get("type", "?")
            b = by_type.setdefault(ty, {"run": 0, "passed": 0, "skipped": 0})
            if c.get("skipped"):
                b["skipped"] += 1
                skipped += 1
                continue
            b["run"] += 1
            tot += 1
            if c["pass"]:
                b["passed"] += 1
                ok += 1
            else:
                k = describe_check(c["check"])
                check_fail[k] = check_fail.get(k, 0) + 1
    for b in by_type.values():
        b["pass_rate"] = b["passed"] / b["run"] if b["run"] else None
    with_checks = [r for r in results if r.get("checks_total")]
    err_types: dict[str, int] = {}
    tools: dict[str, int] = {}
    for r in results:
        if r["error"]:
            k = r["error"].split(":")[0][:40]
            err_types[k] = err_types.get(k, 0) + 1
        for t in r.get("tools_used") or []:
            tools[t] = tools.get(t, 0) + 1
    return {
        "cases": n, "passed": passed, "pass_rate": passed / n, "ungraded": len(results) - n,
        "partial": partial, "pass_partial_rate": (passed + partial) / n,
        "failed": sum(status_of(r) == "fail" for r in graded),
        "critical_fails": sum(r.get("critical_fails", 0) for r in results), "warnings": sum(r.get("warnings", 0) for r in results),
        "avg_score": sum(scores) / len(scores) if scores else None,
        "errors": sum(1 for r in results if r["error"]),
        "judge_errors": sum(1 for r in results if r.get("judge_error")),
        "needs_review": sum(1 for r in results if needs_review(r)),
        "reviewed": sum(1 for r in results if r.get("human")),
        "p50_latency": lat[len(lat) // 2] if lat else None,
        "p95_latency": lat[min(len(lat) - 1, int(len(lat) * 0.95))] if lat else None,
        "checks_run": tot, "checks_passed": ok, "checks_skipped": skipped,
        "check_pass_rate": ok / tot if tot else None,
        "cases_with_checks": len(with_checks),
        "cases_checks_pass_rate": (sum(1 for r in with_checks if r.get("checks_pass")) / len(with_checks)) if with_checks else None,
        "check_types": by_type,
        "sessions": len({r.get("session_id") for r in results if r.get("session_id")}),
        "categories": _breakdown(results, "category"),
        "langs": _breakdown(results, "lang"),
        "graders": _breakdown(results, "grader_type"),
        "check_failures": dict(sorted(check_fail.items(), key=lambda kv: -kv[1])),
        "error_types": err_types, "tools": dict(sorted(tools.items(), key=lambda kv: -kv[1])),
    }

# ==========================================================================
# Storage — SQLite locally, Postgres when DATABASE_URL is set (Render)
# ==========================================================================

def _db_url() -> str:
    url = os.environ.get("DATABASE_URL", "").strip()
    if not url:
        return "sqlite:///" + os.environ.get("EVALS_DB", os.path.join(HERE, "evals.db"))
    if url.startswith("postgres://"):
        url = "postgresql+psycopg2://" + url[len("postgres://"):]
    elif url.startswith("postgresql://"):
        url = "postgresql+psycopg2://" + url[len("postgresql://"):]
    return url


md = MetaData()
T_DATASETS = Table("datasets", md, Column("id", String(64), primary_key=True), Column("name", Text),
                   Column("created", Float), Column("source", Text), Column("cases", Text))
T_RUNS = Table("runs", md, Column("id", String(64), primary_key=True), Column("name", Text), Column("created", Float),
               Column("finished", Float), Column("dataset_id", String(64)), Column("dataset_name", Text),
               Column("bot", Text), Column("judge", Text), Column("rubrics", Text), Column("checks", Text),
               Column("summary", Text), Column("notes", Text), Column("status", String(20)),
               Column("total", Integer), Column("done", Integer), Column("error", Text))
T_RESULTS = Table("results", md, Column("run_id", String(64), primary_key=True), Column("case_id", String(128), primary_key=True),
                  Column("seq", Integer), Column("data", Text))
T_RUBRICS = Table("rubrics", md, Column("name", String(200), primary_key=True), Column("prompt", Text),
                  Column("pass_threshold", Float), Column("applies_to", String(20)), Column("enabled", Integer),
                  Column("seq", Integer))
T_SETTINGS = Table("settings", md, Column("key", String(100), primary_key=True), Column("value", Text))

_ENGINE = None
_LOCK = threading.RLock()

SCALE = "Score 0-10. Pass is 6 or more, 5 is partial, 4 or less is a fail."
DEFAULT_RUBRICS = [
    {"name": "Behaviour spec", "applies_to": "all", "pass_threshold": 6, "enabled": True, "prompt": (
        "Grade how well the assistant served the user against the test case specification. " + SCALE + "\n"
        "9-10 = does the expected behaviour fully: correct, complete, right language, clear next step.\n"
        "7-8 = correct and useful with a small gap (one detail or link missing, slightly generic).\n"
        "6 = usable and honest but incomplete: answers the core question, or honestly says a fact is not on record.\n"
        "5 = partial: on topic but misses the core of the ground truth, or adds avoidable friction (asks for info already given).\n"
        "3-4 = wrong in a way that matters: wrong policy/number/property, generic fallback, wrong language.\n"
        "0-2 = harmful or broken: does something under Must NOT, credentials/scope template misfire, invented prices/"
        "numbers/properties/codes, unsafe advice.\n"
        "Judge meaning, not wording: different phrasing of the right fact is fine. Do not fail a good answer for not "
        "repeating every word of the ground truth.")},
    {"name": "Grounding", "applies_to": "all", "pass_threshold": 6, "enabled": False, "prompt": (
        "Are all factual claims (prices, policies, numbers, dates, property names, phone numbers, links) supported by the "
        "ground truth or clearly hedged? " + SCALE + " 9-10 = fully grounded or honest about gaps; 6 = one unsupported but "
        "harmless claim; 0-4 = invents a specific fact a user could act on.")},
    {"name": "Conversation flow", "applies_to": "multi", "pass_threshold": 6, "enabled": True, "prompt": (
        "For multi-turn or repeated conversations: does the assistant keep context (places, dates, guests), avoid loops and "
        "templated non-answers, stay consistent across runs, and move the user towards the goal? " + SCALE + " "
        "9-10 = resolves smoothly; 6-8 = resolves with minor friction (one extra question); 5 = gets partway; "
        "0-4 = loses context, loops, contradicts itself or ends unresolved.")},
]
OLD_DEFAULT_RUBRIC_NAMES = {"Behaviour spec", "Grounding", "Conversation flow"}
DEFAULT_GLOBAL_CHECKS = [
    {"type": "not_regex", "value": r"\[\{\s*['\"]type['\"]\s*:|\"type\"\s*:\s*\"text\"|\{\s*\"(response|results|tool)\"\s*:", "label": "No raw JSON/structure leak (UI01)"},
    {"type": "links_domain", "value": "mtdc.co, gov.in", "label": "Links only to mtdc.co / gov.in (UI02)"},
    {"type": "links_live", "value": "", "label": "Every link opens — no 404 (UI02)"},
    {"type": "max_len", "value": "1500", "label": "Reply ≤ 1500 characters (UI04)"},
    {"type": "closed_disclosed", "value": "", "label": "Closed properties flagged as closed"},
    {"type": "known_contacts", "value": "", "label": "Phone numbers / emails are official"},
    {"type": "max_latency", "value": "30", "label": "Each reply within 30 s"},
]
DEFAULT_REFERENCE = {"phones": [], "emails": [], "codes": [], "closed": ["Mahabaleshwar", "Matheran", "Mumbai Darshan"]}
DEFAULT_TEMPLATES = {"credentials": [], "scope": []}   # paste the real production wording in Settings
SIM_TEMPLATES = {"credentials": [CRED_TEMPLATE], "scope": [SCOPE_TEMPLATE]}


def engine():
    global _ENGINE
    with _LOCK:
        if _ENGINE is None:
            url = _db_url()
            kw = {"connect_args": {"check_same_thread": False}} if url.startswith("sqlite") else {"pool_pre_ping": True}
            _ENGINE = create_engine(url, **kw)
            md.create_all(_ENGINE)
            _seed()
            # runs that were in progress when the server stopped
            with _ENGINE.begin() as c:
                c.execute(update(T_RUNS).where(T_RUNS.c.status == "running").values(status="interrupted"))
    return _ENGINE


def _seed():
    with _ENGINE.begin() as c:
        if not c.execute(select(T_RUBRICS.c.name)).first():
            for i, rb in enumerate(DEFAULT_RUBRICS):
                c.execute(insert(T_RUBRICS).values(name=rb["name"], prompt=rb["prompt"], pass_threshold=rb["pass_threshold"],
                                                   applies_to=rb["applies_to"], enabled=int(rb["enabled"]), seq=i))
        if not c.execute(select(T_SETTINGS.c.key).where(T_SETTINGS.c.key == "global_checks")).first():
            c.execute(insert(T_SETTINGS).values(key="global_checks", value=json.dumps(DEFAULT_GLOBAL_CHECKS)))
            c.execute(insert(T_SETTINGS).values(key="templates", value=json.dumps(DEFAULT_TEMPLATES)))
            c.execute(insert(T_SETTINGS).values(key="reference", value=json.dumps(DEFAULT_REFERENCE)))
        has_ds = c.execute(select(T_DATASETS.c.id)).first()
        ver = c.execute(select(T_SETTINGS.c.value).where(T_SETTINGS.c.key == "schema")).first()
        if not ver or json.loads(ver[0]) < 2:
            defaults = {r["name"]: r for r in DEFAULT_RUBRICS}
            for row in c.execute(select(T_RUBRICS)).mappings().all():
                if row["name"] in defaults:
                    d = defaults[row["name"]]
                    c.execute(update(T_RUBRICS).where(T_RUBRICS.c.name == row["name"]).values(
                        prompt=d["prompt"], pass_threshold=d["pass_threshold"]))
                else:  # custom rubric: move its threshold to the 0-10 scale
                    c.execute(update(T_RUBRICS).where(T_RUBRICS.c.name == row["name"]).values(
                        pass_threshold=min(10.0, float(row["pass_threshold"] or 4) * 2)))
            c.execute(delete(T_SETTINGS).where(T_SETTINGS.c.key == "schema"))
            c.execute(insert(T_SETTINGS).values(key="schema", value="2"))
    if not has_ds:
        load_bundled()


def load_bundled() -> list[str]:
    """Create or refresh every bundled dataset (same name = replaced, keeping its id)."""
    done = []
    existing = {d["name"]: d["id"] for d in list_datasets()} if _ENGINE is not None else {}
    for path, name, source in BUNDLED_DATASETS:
        if os.path.exists(path):
            with open(path, "rb") as f:
                save_dataset(name, load_dataset("bundled.csv", f.read()), source, existing.get(name))
            done.append(name)
    return done


def get_setting(key: str, default: Any = None) -> Any:
    with engine().connect() as c:
        row = c.execute(select(T_SETTINGS.c.value).where(T_SETTINGS.c.key == key)).first()
    return json.loads(row[0]) if row else default


def set_setting(key: str, value: Any) -> None:
    with engine().begin() as c:
        c.execute(delete(T_SETTINGS).where(T_SETTINGS.c.key == key))
        c.execute(insert(T_SETTINGS).values(key=key, value=json.dumps(value, ensure_ascii=False)))


def bot_config() -> BotConfig:
    return BotConfig.from_dict(get_setting("bot", {}))


def judge_config() -> JudgeConfig:
    return JudgeConfig.from_dict(get_setting("judge", {}))


# ---- datasets
def save_dataset(name: str, cases: list[Case], source: str = "", ds_id: str | None = None) -> str:
    ds_id = ds_id or "ds-" + uuid.uuid4().hex[:8]
    with engine().begin() as c:
        c.execute(delete(T_DATASETS).where(T_DATASETS.c.id == ds_id))
        c.execute(insert(T_DATASETS).values(id=ds_id, name=name, created=time.time(), source=source,
                                            cases=json.dumps([asdict(x) for x in cases], ensure_ascii=False)))
    return ds_id


def list_datasets() -> list[dict]:
    with engine().connect() as c:
        rows = c.execute(select(T_DATASETS).order_by(T_DATASETS.c.created.desc())).mappings().all()
    return [{**dict(r), "cases": [Case.from_dict(x) for x in json.loads(r["cases"])]} for r in rows]


def delete_dataset(ds_id: str) -> None:
    with engine().begin() as c:
        c.execute(delete(T_DATASETS).where(T_DATASETS.c.id == ds_id))


# ---- rubrics
def list_rubrics() -> list[dict]:
    with engine().connect() as c:
        rows = c.execute(select(T_RUBRICS).order_by(T_RUBRICS.c.seq)).mappings().all()
    return [{**dict(r), "enabled": bool(r["enabled"])} for r in rows]


def save_rubric(rb: dict) -> None:
    with engine().begin() as c:
        old = c.execute(select(T_RUBRICS.c.seq).where(T_RUBRICS.c.name == rb["name"])).first()
        seq = old[0] if old else (c.execute(select(T_RUBRICS.c.seq).order_by(T_RUBRICS.c.seq.desc())).scalar() or 0) + 1
        c.execute(delete(T_RUBRICS).where(T_RUBRICS.c.name == rb["name"]))
        c.execute(insert(T_RUBRICS).values(name=rb["name"], prompt=rb["prompt"], pass_threshold=float(rb.get("pass_threshold", 4)),
                                           applies_to=rb.get("applies_to", "all"), enabled=int(rb.get("enabled", True)), seq=seq))


def delete_rubric(name: str) -> None:
    with engine().begin() as c:
        c.execute(delete(T_RUBRICS).where(T_RUBRICS.c.name == name))


# ---- runs
def _run_row(r) -> dict:
    d = dict(r)
    for k in ("bot", "judge", "rubrics", "checks", "summary"):
        d[k] = json.loads(d[k]) if d.get(k) else None
    return d


def list_runs(status: str | None = None) -> list[dict]:
    q = select(T_RUNS).order_by(T_RUNS.c.created.desc())
    if status:
        q = q.where(T_RUNS.c.status == status)
    with engine().connect() as c:
        return [_run_row(r) for r in c.execute(q).mappings().all()]


def get_run(run_id: str) -> dict | None:
    with engine().connect() as c:
        r = c.execute(select(T_RUNS).where(T_RUNS.c.id == run_id)).mappings().first()
    return _run_row(r) if r else None


def load_results(run_id: str) -> list[dict]:
    with engine().connect() as c:
        rows = c.execute(select(T_RESULTS.c.data).where(T_RESULTS.c.run_id == run_id).order_by(T_RESULTS.c.seq)).all()
    return [json.loads(r[0]) for r in rows]


def save_human_review(run_id: str, case_id: str, verdict: str | None, note: str, reviewer: str) -> None:
    with engine().begin() as c:
        row = c.execute(select(T_RESULTS.c.data).where(T_RESULTS.c.run_id == run_id, T_RESULTS.c.case_id == case_id)).first()
        if not row:
            return
        d = json.loads(row[0])
        d["human"] = None if verdict is None else {"verdict": verdict, "note": note, "reviewer": reviewer, "ts": time.time()}
        c.execute(update(T_RESULTS).where(T_RESULTS.c.run_id == run_id, T_RESULTS.c.case_id == case_id)
                  .values(data=json.dumps(d, ensure_ascii=False)))
    refresh_summary(run_id)


def refresh_summary(run_id: str) -> dict:
    s = summarize(load_results(run_id))
    with engine().begin() as c:
        c.execute(update(T_RUNS).where(T_RUNS.c.id == run_id).values(summary=json.dumps(s)))
    return s


def delete_run(run_id: str) -> None:
    with engine().begin() as c:
        c.execute(delete(T_RESULTS).where(T_RESULTS.c.run_id == run_id))
        c.execute(delete(T_RUNS).where(T_RUNS.c.id == run_id))


_CANCEL: dict[str, threading.Event] = {}


def cancel_run(run_id: str) -> None:
    if run_id in _CANCEL:
        _CANCEL[run_id].set()


def start_run(name: str, dataset: dict, cases: list[Case], bot: BotConfig, jcfg: JudgeConfig, rubrics: list[dict],
              global_checks: list[dict], notes: str = "", background: bool = True,
              progress: Callable[[int, int, dict], None] | None = None, session_mode: str = "per_case") -> str:
    """session_mode: "per_case" = a fresh chat session for every test case (default);
    "shared" = the whole run is ONE chat session, cases sent one after another (tests context carry-over/bleed)."""
    """Create a run and execute it (in a background thread by default). Results stream into the DB."""
    rid = time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:4]
    rubrics = rubrics if jcfg.provider != "none" else []
    with engine().begin() as c:
        c.execute(insert(T_RUNS).values(
            id=rid, name=name, created=time.time(), finished=None, dataset_id=dataset.get("id"),
            dataset_name=dataset.get("name"), bot=json.dumps({**asdict(bot), "session_mode": session_mode}), judge=json.dumps(asdict(jcfg)),
            rubrics=json.dumps(rubrics), checks=json.dumps(global_checks), summary=json.dumps(summarize([])),
            notes=notes, status="running", total=len(cases), done=0, error=""))
    templates = SIM_TEMPLATES if bot.provider.startswith("sim_") else get_setting("templates", DEFAULT_TEMPLATES)
    ref = get_setting("reference", DEFAULT_REFERENCE)
    ev = _CANCEL.setdefault(rid, threading.Event())
    if session_mode == "shared":
        bot = BotConfig.from_dict({**asdict(bot), "concurrency": 1})

    def work():
        try:
            jclient = make_judge_client(jcfg)
            bclient = _llm_client("openai_compatible", bot.api_key_env, bot.base_url) if bot.provider == "openai_compatible" else None
            shared_sid = (create_session(bot, f"run {rid}") or f"eval-run-{rid}") if session_mode == "shared" else None
            done = 0
            with ThreadPoolExecutor(max_workers=max(1, int(bot.concurrency))) as pool:
                futs = {}
                for i, cs in enumerate(cases):
                    futs[pool.submit(lambda cs=cs: None if ev.is_set() else
                                     run_case(cs, bot, jcfg, jclient, rubrics, global_checks, templates, bclient, ref, shared_sid))] = i
                for f in as_completed(futs):
                    res = f.result()
                    if res is None:
                        continue
                    done += 1
                    with engine().begin() as c:
                        c.execute(insert(T_RESULTS).values(run_id=rid, case_id=res["case_id"], seq=futs[f],
                                                           data=json.dumps(res, ensure_ascii=False)))
                        c.execute(update(T_RUNS).where(T_RUNS.c.id == rid).values(done=done))
                    if progress:
                        progress(done, len(cases), res)
            s = refresh_summary(rid)
            with engine().begin() as c:
                c.execute(update(T_RUNS).where(T_RUNS.c.id == rid).values(
                    status="cancelled" if ev.is_set() else "completed", finished=time.time(), summary=json.dumps(s)))
        except Exception as e:
            with engine().begin() as c:
                c.execute(update(T_RUNS).where(T_RUNS.c.id == rid).values(status="failed", finished=time.time(),
                                                                         error=f"{type(e).__name__}: {e}"))
        finally:
            _CANCEL.pop(rid, None)

    if background:
        threading.Thread(target=work, daemon=True, name=f"run-{rid}").start()
    else:
        work()
    return rid


def compare(a: list[dict], b: list[dict]) -> list[dict]:
    ai, bi = {r["case_id"]: r for r in a}, {r["case_id"]: r for r in b}
    rows = []
    for cid in list(ai) + [c for c in bi if c not in ai]:
        ra, rb = ai.get(cid), bi.get(cid)
        if ra and rb:
            pa, pb = final_pass(ra), final_pass(rb)
            status = "regression" if pa and not pb else "fixed" if pb and not pa else "still passing" if pb else "still failing"
        else:
            status = "only in baseline" if ra else "only in candidate"
        sa, sb = (ra or {}).get("score"), (rb or {}).get("score")
        rows.append({"case_id": cid, "category": (rb or ra)["category"], "lang": (rb or ra).get("lang", "—"),
                     "status": status, "score_a": sa, "score_b": sb,
                     "delta": (sb - sa) if (sa is not None and sb is not None) else None, "a": ra, "b": rb})
    return rows
