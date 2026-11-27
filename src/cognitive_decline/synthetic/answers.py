"""Simulated quiz answers for the synthetic data: raw answers that hit given target item scores.

Used only by the data generator. The monitoring system never simulates answers; it grades them
(`cognitive_decline.monitoring_system.quiz`).
"""
from cognitive_decline.monitoring_system.quiz import ADMINS, MONTHS, WEEKDAYS

INTRUSIONS = ["apple", "car", "dog", "window", "money", "street", "flower", "chair", "bread", "lake"]


def _recall(rng, words, n_correct):
    said = list(rng.choice(words, n_correct, replace=False))
    if rng.random() < 0.25:  # occasional intrusion (a word not on the list)
        said.append(str(rng.choice(INTRUSIONS)))
    rng.shuffle(said)
    return [str(w) for w in said]


def _serial7(rng, n_correct):
    wrong = set(rng.choice(5, 5 - n_correct, replace=False).tolist())
    prev, out = 100, []
    for i in range(5):
        if i in wrong:
            ans = prev - 7 + int(rng.choice([-3, -2, -1, 1, 2, 3]))
        else:
            ans = prev - 7
        out.append(ans)
        prev = ans
    return out


def _backwards(rng, score):
    right = list(range(20, 10, -1))
    def slip():
        s = right.copy()
        i = int(rng.integers(1, 9))
        s[i], s[i + 1] = s[i + 1], s[i]
        return s
    if score == 2:
        return [right]
    if score == 1:
        return [slip(), right]
    return [slip(), slip()]


def _wrong_date(rng, key):
    return {
        "month": MONTHS[(MONTHS.index(key["month"]) + int(rng.choice([-1, 1]))) % 12],
        "day": int(rng.choice([d for d in range(max(1, key["day"] - 3), min(28, key["day"] + 3) + 1)
                               if d != key["day"]])),
        "year": key["year"] + int(rng.choice([-1, -2, 1])),
        "weekday": WEEKDAYS[(WEEKDAYS.index(key["weekday"]) + int(rng.choice([1, 2, 3, 4, 5, 6]))) % 7],
    }


def simulate_answers(rng, key, targets):
    """Answers that score exactly `targets` (dict of item -> score, keys as in quiz.ITEM_MAX) against `key`."""
    wrong = _wrong_date(rng, key)
    date_ans = {f: (key[f] if targets[t] else wrong[f])
                for f, t in [("month", "mo"), ("day", "dy"), ("year", "yr"), ("weekday", "dw")]}
    past = [a for a in ADMINS if a[1] != key["president"]]
    return {
        "immediate_recall": _recall(rng, key["words"], targets["iword"]),
        "delayed_recall": _recall(rng, key["words"], targets["dword"]),
        "date": date_ans,
        "serial7": _serial7(rng, targets["ser7"]),
        "backwards_count": _backwards(rng, targets["bwc20"]),
        "scissors": "scissors" if targets["scis"] else str(rng.choice(["knife", "don't know"])),
        "cactus": "cactus" if targets["cact"] else str(rng.choice(["palm tree", "don't know", "sagebrush"])),
        "president": key["president"] if targets["pres"] else str(rng.choice([a[1] for a in past] + ["don't know"])),
        "vp": key["vp"] if targets["vp"] else str(rng.choice([a[2] for a in past if a[2] != key["vp"]] + ["don't know"])),
    }
