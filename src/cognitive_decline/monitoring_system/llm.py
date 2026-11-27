"""LLM clients: a free stub for testing, Claude, and a cache in front of both.

Where this sits: the only module that talks to an LLM. The detector builds prompts; this module
sends them. Swapping one client for the other changes nothing else in the system, because both offer
the same interface: `complete(system, messages, meta) -> Reply`, where `messages` is the chat so far,
[{"role": "user" | "assistant", "content": str}, ...], ending with a user message (detector.py).
(An interface is the agreed shape of a function: its name, inputs and output. Code written against
it works with any implementation.)

The cache: every prompt and answer is saved to a SQLite file, keyed by a fingerprint (hash) of the
client + prompt. The same prompt is never sent twice. That gives three things at once:
  - the baseline's identical check-ins are answered once (big saving)
  - resume: re-running the same command after a crash or a dropped connection replays every
    answered month from the cache for free and continues where it stopped
  - every prompt and answer is on disk to read when a flag looks wrong
"""
import hashlib
import json
import sqlite3
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, fields
from pathlib import Path

import anthropic

# USD per million tokens (input, output), for prompts up to 100K tokens. Used to report run cost.
PRICE_PER_MTOK = {"claude-haiku-5-5": (0.10, 0.50)}
# Prompt caching prices, as multiples of the input price: writing the cache costs a bit more,
# reading it back costs a tenth.
CACHE_WRITE_PRICE, CACHE_READ_PRICE = 1.25, 0.10

# The detector's answer. Structured output makes Claude always reply in exactly this shape.
DECISION_SCHEMA = {
    "type": "object",
    "properties": {
        "flag": {"type": "boolean"},
        "reason": {"type": "string"},
    },
    "required": ["flag", "reason"],
    "additionalProperties": False,
}


@dataclass
class Tokens:
    """Tokens used by one call, or summed over a run. Thinking tokens count as output. Input is split
    three ways: uncached, written to the prompt cache, and read from it."""
    input: int = 0
    output: int = 0
    cache_write: int = 0
    cache_read: int = 0

    def __iadd__(self, other: "Tokens") -> "Tokens":
        for f in fields(self):
            setattr(self, f.name, getattr(self, f.name) + getattr(other, f.name))
        return self

    def cost_usd(self, model: str) -> float:
        price_in, price_out = PRICE_PER_MTOK.get(model, (0.0, 0.0))  # the stub is free
        billed_input = self.input + CACHE_WRITE_PRICE * self.cache_write + CACHE_READ_PRICE * self.cache_read
        return (price_in * billed_input + price_out * self.output) / 1e6


@dataclass
class Reply:
    """One LLM answer and the tokens it used."""
    text: str
    tokens: Tokens = field(default_factory=Tokens)


class StubLLM:
    """A fake LLM that flags any total of 15 or less. Free and instant.

    A stub is a placeholder that returns fake data so the rest of the code can run. Use it to test
    the whole loop (memory, feedback, output file) before spending money. Its numbers mean
    nothing about how good the real model would be.
    """
    model = name = "stub"

    def complete(self, system: str, messages: list[dict], meta: dict) -> Reply:
        flag = meta["total"] <= 15
        return Reply(json.dumps({"flag": flag, "reason": "stub rule"}))


class ClaudeLLM:
    """Claude through the Anthropic Python SDK. Reads ANTHROPIC_API_KEY from the environment (evals load it from .env)."""

    def __init__(self, model: str, max_tokens: int, effort: str):
        # max_retries: the SDK waits and retries on rate limits (429), overload and dropped
        # connections, which are common with many parallel calls.
        self.client = anthropic.Anthropic(max_retries=6)
        self.model, self.max_tokens, self.effort = model, max_tokens, effort
        self.name = f"{model} effort={effort}"  # part of the cache key: new settings, new answers

    def complete(self, system: str, messages: list[dict], meta: dict) -> Reply:
        # Prompt caching (cached tokens are read back at a tenth of the input price). In the memory
        # version, everything up to the last answer (instructions included) reappears at the start
        # of the same patient's next prompt. A marker on the last assistant message caches it; next
        # month the marker sits two messages later, Anthropic finds this month's entry just behind
        # it, reads it, and writes only the newly added month. Anthropic caches only prefixes of at
        # least 512 tokens (Haiku 5.5), so the instructions alone (the baseline) are not cached, and
        # a conversation starts being cached after its first few months.
        sent = [{"role": m["role"], "content": [{"type": "text", "text": m["content"]}]} for m in messages]
        if len(sent) > 1:
            sent[-2]["content"][0]["cache_control"] = {"type": "ephemeral"}
        resp = self.client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,  # room for a little thinking plus the short JSON answer
            system=system,
            messages=sent,
            output_config={
                # How much the model thinks first; "low" suits a short judgement.
                "effort": self.effort,
                # Structured output: the answer is always valid JSON in this shape.
                "format": {"type": "json_schema", "schema": DECISION_SCHEMA},
            },
        )
        # The answer is the text block; any thinking blocks come before it. A refusal or an answer
        # cut off at max_tokens has no usable text, and the detector reports it as a parse error.
        text = next((b.text for b in resp.content if b.type == "text"), "")
        u = resp.usage
        return Reply(text, Tokens(u.input_tokens, u.output_tokens,
                                  u.cache_creation_input_tokens or 0, u.cache_read_input_tokens or 0))


class CachedLLM:
    """Wraps any client with a SQLite cache, sends uncached prompts in parallel, and keeps the
    run's totals: cache hits, real calls, tokens and time.

    Parallel calls: one month can need thousands of calls, and each takes about a second. Sending
    them one at a time would take days on the test set. `complete_many` sends up to `max_workers`
    at once using a thread pool (several threads waiting on the network at the same time).
    All cache reads and writes and all counting stay in the main thread, because a SQLite
    connection must not be shared across threads; only the network calls run in the pool.
    """

    def __init__(self, client, cache_path: Path, max_workers: int = 8):
        self.client = client
        self.max_workers = max_workers
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(cache_path)
        self.db.execute("CREATE TABLE IF NOT EXISTS cache "
                        "(key TEXT PRIMARY KEY, model TEXT, system TEXT, messages TEXT, response TEXT)")
        self.hits = self.misses = 0                   # answered from the cache / real calls
        self.tokens = Tokens()                        # summed over real calls; cache hits cost nothing
        self.call_seconds = 0.0                       # summed over real calls

    def _key(self, system: str, messages: list[dict]) -> str:
        """Fingerprint of client + prompt. Same prompt, same key, same cached answer."""
        return hashlib.sha256(f"{self.client.name}\n{system}\n{json.dumps(messages)}".encode()).hexdigest()

    def _timed_complete(self, system: str, messages: list[dict], meta: dict) -> tuple[Reply, float]:
        started = time.time()
        reply = self.client.complete(system, messages, meta)
        return reply, time.time() - started

    def complete_many(self, requests: list[tuple[str, list[dict], dict]]) -> list[str]:
        """Answer a list of (system, messages, meta) prompts. Returns answer texts in the same order.

        1. look every prompt up in the cache (main thread)
        2. send each DIFFERENT uncached prompt once, in parallel (thread pool)
        3. count tokens and time, and save the new answers to the cache (main thread)
        """
        keys = [self._key(s, u) for s, u, _ in requests]
        answers: dict[str, str] = {}
        for k in set(keys):
            row = self.db.execute("SELECT response FROM cache WHERE key = ?", (k,)).fetchone()
            if row:
                answers[k] = row[0]

        # Uncached prompts, each only once even if several patients sent the identical prompt
        todo = {}
        for k, req in zip(keys, requests):
            if k not in answers and k not in todo:
                todo[k] = req
        # hits = answers that cost nothing: already cached, or a repeat of a prompt sent this batch
        self.hits += len(keys) - len(todo)
        self.misses += len(todo)

        if todo:
            with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
                futures = {k: pool.submit(self._timed_complete, *req) for k, req in todo.items()}
                for k, fut in futures.items():
                    reply, seconds = fut.result()  # re-raises any API error here, in the main thread
                    answers[k] = reply.text
                    self.tokens += reply.tokens
                    self.call_seconds += seconds
            # First answer saved wins. Runs sharing this cache in parallel can send the same prompt at
            # the same moment and get slightly different answers; every run then uses the saved one,
            # so parallel runs agree and a resumed run replays exactly what it used before.
            self.db.executemany("INSERT OR IGNORE INTO cache VALUES (?, ?, ?, ?, ?)",
                                [(k, self.client.name, s, json.dumps(m), answers[k]) for k, (s, m, _) in todo.items()])
            self.db.commit()  # saved after every batch, so a crash loses at most one month's calls
            for k in todo:
                answers[k] = self.db.execute("SELECT response FROM cache WHERE key = ?", (k,)).fetchone()[0]
        return [answers[k] for k in keys]

    def usage(self) -> dict:
        """Tokens, cost and time of this run's real calls, for the run report."""
        t = self.tokens
        return {"input_tokens": t.input, "cache_write_tokens": t.cache_write, "cache_read_tokens": t.cache_read,
                "output_tokens": t.output, "cost_usd": round(t.cost_usd(self.client.model), 6),
                "seconds_per_call": round(self.call_seconds / self.misses, 2) if self.misses else None}

    def close(self):
        self.db.commit()
        self.db.close()


def make_llm(cfg, cache_path: Path) -> CachedLLM:
    """Build the client the config asks for, wrapped in the cache."""
    client = StubLLM() if cfg.llm == "stub" else ClaudeLLM(cfg.model, cfg.max_tokens, cfg.effort)
    return CachedLLM(client, cache_path, max_workers=cfg.max_workers)
