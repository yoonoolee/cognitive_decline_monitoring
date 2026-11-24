"""LLM clients: a free stub for testing, the real Claude client, and a cache in front of both.

Where this sits: the only module that talks to an LLM. The detector builds prompts; this module
sends them. Swapping stub for Claude changes nothing else in the harness, because both offer the
same interface: `complete(system, user, meta) -> str`. (An interface is the agreed shape of a
function: its name, inputs and output. Code written against it works with any implementation.)

The cache: every prompt and answer is saved to a SQLite file, keyed by a fingerprint (hash) of the
model + prompt. The same prompt is never paid for twice. That gives three things at once:
  - the baseline's identical check-ins are answered once (big saving)
  - re-running after a crash continues where it stopped
  - every prompt and answer is on disk to read when a flag looks wrong
"""
import hashlib
import json
import sqlite3
from pathlib import Path


class StubLLM:
    """A fake LLM that returns a canned answer from simple rules. Free and instant.

    A stub is a placeholder that returns fake data so the rest of the code can run. Use it to test
    the whole loop (memory, gate, feedback, output file) before spending money. Its numbers mean
    nothing about how good Claude would be.
    """
    name = "stub"

    def complete(self, system: str, user: str, meta: dict) -> str:
        total = meta["total"]
        flag = total <= 15
        drop, change = meta.get("drop"), meta.get("change_24")
        if drop is not None and drop <= -5 and meta["note_tag"] != "may_affect":
            flag = True
        if change is not None and change <= -6:
            flag = True
        if meta.get("lesson_rate") is not None:
            if meta["lesson_rate"] >= 0.8:
                flag = True
            elif meta["lesson_rate"] <= 0.2:
                flag = False
        conf = 0.6 if 13 <= total <= 18 else 0.85
        return json.dumps({"flag": flag, "confidence": conf, "reason": "stub rule"})


class ClaudeLLM:
    """The real thing: Claude through the Anthropic Python SDK. Needs ANTHROPIC_API_KEY set."""

    def __init__(self, model: str, max_tokens: int):
        import anthropic  # imported here so the stub works even without the package installed
        self.client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY from the environment
        self.model, self.max_tokens = model, max_tokens
        self.name = model

    def complete(self, system: str, user: str, meta: dict) -> str:
        resp = self.client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            temperature=0,  # as repeatable as possible: same prompt, same answer
            system=system,
            messages=[{"role": "user", "content": user}],
        )
        return resp.content[0].text


class CachedLLM:
    """Wraps any client with a SQLite cache. Counts hits (free) and misses (real calls)."""

    def __init__(self, client, cache_path: Path):
        self.client = client
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(cache_path)
        self.db.execute("CREATE TABLE IF NOT EXISTS cache "
                        "(key TEXT PRIMARY KEY, model TEXT, system TEXT, user TEXT, response TEXT)")
        self.hits = self.misses = 0

    def complete(self, system: str, user: str, meta: dict) -> str:
        key = hashlib.sha256(f"{self.client.name}\n{system}\n{user}".encode()).hexdigest()
        row = self.db.execute("SELECT response FROM cache WHERE key = ?", (key,)).fetchone()
        if row:
            self.hits += 1
            return row[0]
        self.misses += 1
        response = self.client.complete(system, user, meta)
        self.db.execute("INSERT INTO cache VALUES (?, ?, ?, ?, ?)",
                        (key, self.client.name, system, user, response))
        if self.misses % 200 == 0:
            self.db.commit()  # save to disk every 200 new calls, so a crash loses little
        return response

    def close(self):
        self.db.commit()
        self.db.close()


def make_llm(cfg, cache_path: Path) -> CachedLLM:
    """Build the client the config asks for, wrapped in the cache."""
    client = StubLLM() if cfg.llm == "stub" else ClaudeLLM(cfg.model, cfg.max_tokens)
    return CachedLLM(client, cache_path)
