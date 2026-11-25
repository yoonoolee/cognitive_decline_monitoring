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
from concurrent.futures import ThreadPoolExecutor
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
        # Reads ANTHROPIC_API_KEY from the environment. max_retries: the SDK waits and retries on
        # rate-limit (429) and overload errors, which are common with many parallel calls.
        self.client = anthropic.Anthropic(max_retries=6)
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
    """Wraps any client with a SQLite cache and sends uncached prompts in parallel.

    Counts hits (answered from the cache, free) and misses (real calls).

    Parallel calls: one month can need thousands of calls, and each takes about a second. Sending
    them one at a time would take days on the test set. `complete_many` sends up to `max_workers`
    at once using a thread pool (several threads waiting on the network at the same time).
    All cache reads and writes stay in the main thread, because a SQLite connection must not be
    shared across threads; only the network calls run in the pool.
    """

    def __init__(self, client, cache_path: Path, max_workers: int = 8):
        self.client = client
        self.max_workers = max_workers
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(cache_path)
        self.db.execute("CREATE TABLE IF NOT EXISTS cache "
                        "(key TEXT PRIMARY KEY, model TEXT, system TEXT, user TEXT, response TEXT)")
        self.hits = self.misses = 0

    def _key(self, system: str, user: str) -> str:
        """Fingerprint of model + prompt. Same prompt, same key, same cached answer."""
        return hashlib.sha256(f"{self.client.name}\n{system}\n{user}".encode()).hexdigest()

    def complete_many(self, requests: list[tuple[str, str, dict]]) -> list[str]:
        """Answer a list of (system, user, meta) prompts. Returns answers in the same order.

        1. look every prompt up in the cache (main thread)
        2. send each DIFFERENT uncached prompt once, in parallel (thread pool)
        3. save the new answers to the cache (main thread)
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
            # ThreadPoolExecutor runs client.complete on several prompts at once.
            with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
                futures = {k: pool.submit(self.client.complete, *req) for k, req in todo.items()}
                for k, fut in futures.items():
                    answers[k] = fut.result()  # re-raises any API error here, in the main thread
            self.db.executemany("INSERT OR REPLACE INTO cache VALUES (?, ?, ?, ?, ?)",
                                [(k, self.client.name, s, u, answers[k]) for k, (s, u, _) in todo.items()])
            self.db.commit()  # saved after every batch, so a crash loses at most one month's calls
        return [answers[k] for k in keys]

    def close(self):
        self.db.commit()
        self.db.close()


def make_llm(cfg, cache_path: Path) -> CachedLLM:
    """Build the client the config asks for, wrapped in the cache."""
    client = StubLLM() if cfg.llm == "stub" else ClaudeLLM(cfg.model, cfg.max_tokens)
    return CachedLLM(client, cache_path, max_workers=cfg.max_workers)
