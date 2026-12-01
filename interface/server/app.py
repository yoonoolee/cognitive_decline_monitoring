"""API for the interface.

History comes from snapshot.json (eval-shaped output of the stub detector).
A check-in typed in the patient view is graded by the monitoring system's scorer
and flagged by the same stub. Nothing here calls the model.
"""
import datetime as dt
import json
import threading
from copy import deepcopy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from cognitive_decline.monitoring_system.detector import parse_decision
from cognitive_decline.monitoring_system.llm import StubLLM
from cognitive_decline.monitoring_system.patient_memory import domain_scores
from cognitive_decline.monitoring_system.quiz import ADMINS, MONTHS, WEEKDAYS, score_checkin, word_list_for

ROOT = Path(__file__).resolve().parent
SNAPSHOT = json.loads((ROOT / "snapshot.json").read_text())
LIVE = ROOT / "live.json"
STUB = StubLLM()
LOCK = threading.Lock()


def add_month(iso):
    y, m, d = (int(x) for x in iso.split("-"))
    m += 1
    if m > 12:
        y, m = y + 1, 1
    while d > 0:
        try:
            return dt.date(y, m, d).isoformat()
        except ValueError:
            d -= 1
    return dt.date(y, m, 1).isoformat()


def apply_live(panel):
    if not LIVE.exists():
        return panel
    live = json.loads(LIVE.read_text())
    by_id = {p["id"]: p for p in panel["patients"]}
    for pid, extra in live.get("months", {}).items():
        if pid in by_id:
            by_id[pid]["months"].extend(extra)
    for pid, reviews in live.get("reviews", {}).items():
        patient = by_id.get(pid)
        if not patient:
            continue
        for month in patient["months"]:
            saved = reviews.get(str(month["month"]))
            if saved:
                month["review"] = saved
    return panel


def persist(panel):
    base = {p["id"]: p for p in SNAPSHOT["patients"]}
    months, reviews = {}, {}
    for p in panel["patients"]:
        n = len(base[p["id"]]["months"])
        extra = p["months"][n:]
        if extra:
            months[p["id"]] = extra
        for month, original in zip(p["months"], base[p["id"]]["months"]):
            if month["review"] != original["review"]:
                reviews.setdefault(p["id"], {})[str(month["month"])] = month["review"]
    LIVE.write_text(json.dumps({"months": months, "reviews": reviews}))


PANEL = apply_live(deepcopy(SNAPSHOT))


def patient(pid):
    return next((p for p in PANEL["patients"] if p["id"] == pid), None)


def canon(value, choices):
    text = str(value or "").strip().lower()
    exact = [c for c in choices if c.lower() == text]
    if exact:
        return exact[0]
    if len(text) >= 3:
        prefix = [c for c in choices if c.lower().startswith(text)]
        if len(prefix) == 1:
            return prefix[0]
    return str(value or "").strip()


def as_int(value, default=0):
    try:
        return int(str(value).strip())
    except (TypeError, ValueError):
        return default


def answers_from(body):
    date = body.get("date") or {}
    serial = [as_int(n) for n in (body.get("serial7") or [])][:5]
    serial += [0] * (5 - len(serial))
    tries = [[as_int(n) for n in t] for t in (body.get("backwards") or []) if isinstance(t, list)] or [[]]
    return {
        "immediate_recall": [str(w).strip().lower() for w in body.get("immediate") or [] if str(w).strip()],
        "delayed_recall": [str(w).strip().lower() for w in body.get("delayed") or [] if str(w).strip()],
        "date": {
            "month": canon(date.get("month"), MONTHS),
            "day": as_int(date.get("day"), -1),
            "year": as_int(date.get("year"), -1),
            "weekday": canon(date.get("weekday"), WEEKDAYS),
        },
        "serial7": serial,
        "backwards_count": tries,
        "scissors": str(body.get("scissors") or ""),
        "cactus": str(body.get("cactus") or ""),
        "president": canon(body.get("president"), [a[1] for a in ADMINS]),
        "vp": canon(body.get("vp"), [a[2] for a in ADMINS]),
    }


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        print("%s %s" % (self.command, self.path), flush=True)

    def send(self, code, payload):
        raw = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(raw)

    def body(self):
        n = int(self.headers.get("Content-Length", 0))
        return json.loads(self.rfile.read(n) or b"{}")

    def do_OPTIONS(self):
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def do_GET(self):
        url = urlparse(self.path)
        if url.path == "/api/panel":
            with LOCK:
                self.send(200, PANEL)
            return
        if url.path == "/api/next":
            pid = parse_qs(url.query).get("patient", [""])[0]
            with LOCK:
                found = patient(pid)
            if not found:
                self.send(404, {"error": "unknown patient"})
                return
            month = found["months"][-1]["month"] + 1
            self.send(200, {"patient": pid, "month": month, "words": word_list_for(month)})
            return
        self.send(404, {"error": "not found"})

    def do_POST(self):
        url = urlparse(self.path)
        try:
            body = self.body()
        except json.JSONDecodeError:
            self.send(400, {"error": "bad json"})
            return
        if url.path == "/api/review":
            self.review(body)
            return
        if url.path == "/api/checkin":
            self.checkin(body)
            return
        self.send(404, {"error": "not found"})

    def review(self, body):
        verdict = body.get("review")
        if verdict not in ("confirm", "dismiss"):
            self.send(400, {"error": "review must be confirm or dismiss"})
            return
        with LOCK:
            found = patient(body.get("patient"))
            if not found:
                self.send(404, {"error": "unknown patient"})
                return
            month = next((m for m in found["months"] if m["month"] == body.get("month")), None)
            if not month:
                self.send(404, {"error": "unknown month"})
                return
            month["review"] = verdict
            persist(PANEL)
            self.send(200, found)

    def checkin(self, body):
        with LOCK:
            found = patient(body.get("patient"))
            if not found:
                self.send(404, {"error": "unknown patient"})
                return
            last = found["months"][-1]
            month = last["month"] + 1
            date = add_month(last["date"])
            try:
                scores = domain_scores(score_checkin(date, month, json.dumps(answers_from(body))))
            except (KeyError, TypeError, ValueError):
                self.send(400, {"error": "could not score"})
                return
            decision = parse_decision(STUB.complete("", [], {"total": scores["total"]}).text)
            record = {
                "month": month,
                "date": date,
                "memory": scores["memory"],
                "orientation": scores["orientation"],
                "attention": scores["attention"],
                "naming": scores["naming"],
                "total": scores["total"],
                "flag": bool(decision["flag"]),
                "review": None,
            }
            found["months"].append(record)
            persist(PANEL)
            self.send(200, {"patient": found, "month": record})


def main():
    server = ThreadingHTTPServer(("127.0.0.1", 8787), Handler)
    print("interface api http://127.0.0.1:8787", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
