"""Monthly check-in quiz: the Modified Hurd quiz items, answer keys, simulated answers, and the scorer.

Tasks (same as HRS, so every Hurd quiz input is covered):
  immediate + delayed word recall (10-word HRS lists), date naming (month, day, year, weekday),
  serial 7s from 100, backwards count from 20, scissors, cactus, president, vice president.

`simulate_answers` writes answers that hit given target item scores; `score_answers` grades
answers from scratch. Generation checks score(simulate(targets)) == targets for every check-in.
"""
import datetime as dt

import numpy as np

# The four HRS 10-word lists (HRS Core 2022 codebook, SD182 code frame; English words)
WORD_LISTS = [
    ["book", "child", "gold", "hotel", "king", "market", "paper", "river", "skin", "tree"],
    ["butter", "college", "dollar", "earth", "flag", "home", "machine", "ocean", "sky", "wife"],
    ["blood", "corner", "engine", "girl", "house", "letter", "rock", "shoes", "valley", "woman"],
    ["baby", "church", "doctor", "fire", "garden", "palace", "sea", "table", "village", "water"],
]
ALL_WORDS = sorted({w for lst in WORD_LISTS for w in lst})
INTRUSIONS = ["apple", "car", "dog", "window", "money", "street", "flower", "chair", "bread", "lake"]

# (start date, president, vice president)
ADMINS = [
    (dt.date(1993, 1, 20), "Bill Clinton", "Al Gore"),
    (dt.date(2001, 1, 20), "George W. Bush", "Dick Cheney"),
    (dt.date(2009, 1, 20), "Barack Obama", "Joe Biden"),
    (dt.date(2017, 1, 20), "Donald Trump", "Mike Pence"),
    (dt.date(2021, 1, 20), "Joe Biden", "Kamala Harris"),
]
WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
MONTHS = ["January", "February", "March", "April", "May", "June", "July",
          "August", "September", "October", "November", "December"]

ITEMS = ["iword", "dword", "mo", "dy", "yr", "dw", "ser7", "bwc20", "scis", "cact", "pres", "vp"]


def admin_on(date):
    cur = ADMINS[0]
    for a in ADMINS:
        if date >= a[0]:
            cur = a
    return cur


def word_list_for(month_number):
    """Rotate through the 4 lists month by month (reduces practice effect)."""
    return WORD_LISTS[month_number % 4]


def answer_key(date, month_number):
    pres, vp = admin_on(date)[1:]
    return {
        "words": word_list_for(month_number),
        "month": MONTHS[date.month - 1], "day": date.day, "year": date.year,
        "weekday": WEEKDAYS[date.weekday()],
        "scissors": "scissors", "cactus": "cactus", "president": pres, "vp": vp,
    }


# ---------------------------------------------------------------- simulate answers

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
    """Answers that score exactly `targets` (dict of ITEMS -> int) against `key`."""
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


# ---------------------------------------------------------------- scorer

def score_answers(key, ans):
    words = set(key["words"])
    sc = {
        "iword": len(words & set(ans["immediate_recall"])),
        "dword": len(words & set(ans["delayed_recall"])),
        "mo": int(ans["date"]["month"] == key["month"]),
        "dy": int(ans["date"]["day"] == key["day"]),
        "yr": int(ans["date"]["year"] == key["year"]),
        "dw": int(ans["date"]["weekday"] == key["weekday"]),
        "scis": int(ans["scissors"].strip().lower() == "scissors"),
        "cact": int(ans["cactus"].strip().lower() == "cactus"),
        "pres": int(ans["president"] == key["president"]),
        "vp": int(ans["vp"] == key["vp"]),
    }
    # Serial 7s: each answer is right if it is 7 less than the previous answer (HRS rule)
    prev, n = 100, 0
    for a in ans["serial7"]:
        n += int(a == prev - 7)
        prev = a
    sc["ser7"] = n
    # Backwards count: 2 = right on first try, 1 = right on second try, 0 = wrong
    right = list(range(20, 10, -1))
    tries = ans["backwards_count"]
    sc["bwc20"] = 2 if tries[0] == right else 1 if len(tries) > 1 and tries[1] == right else 0
    return sc
