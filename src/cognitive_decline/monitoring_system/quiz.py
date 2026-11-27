"""The monthly check-in quiz: items, answer keys and the scorer.

Tasks (same as HRS, so every Modified Hurd quiz input is covered):
  immediate + delayed word recall (10-word HRS lists), date naming (month, day, year, weekday),
  serial 7s from 100, backwards count from 20, scissors, cactus, president, vice president.

The monitoring system grades raw answers with `score_checkin`. The synthetic data generator
writes answers with `cognitive_decline.synthetic.answers.simulate_answers` and checks
score(simulate(targets)) == targets for every check-in.
"""
import datetime as dt
import json

# The four HRS 10-word lists (HRS Core 2022 codebook, SD182 code frame; English words)
WORD_LISTS = [
    ["book", "child", "gold", "hotel", "king", "market", "paper", "river", "skin", "tree"],
    ["butter", "college", "dollar", "earth", "flag", "home", "machine", "ocean", "sky", "wife"],
    ["blood", "corner", "engine", "girl", "house", "letter", "rock", "shoes", "valley", "woman"],
    ["baby", "church", "doctor", "fire", "garden", "palace", "sea", "table", "village", "water"],
]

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

# The 12 graded quiz items, with the highest possible score on each.
ITEM_MAX = {
    "iword": 10, "dword": 10,                 # immediate / delayed recall of 10 words
    "mo": 1, "dy": 1, "yr": 1, "dw": 1,       # date naming: month, day, year, weekday
    "ser7": 5, "bwc20": 2,                    # serial 7s, counting backwards from 20
    "scis": 1, "cact": 1, "pres": 1, "vp": 1, # naming: scissors, cactus, president, vice president
}
SCORE_COLS = [f"score_{item}" for item in ITEM_MAX]
TOTAL_MAX = sum(ITEM_MAX.values())  # 35


def admin_on(date):
    """(start date, president, vice president) in office on `date`."""
    cur = ADMINS[0]
    for a in ADMINS:
        if date >= a[0]:
            cur = a
    return cur


def word_list_for(month_number):
    """Rotate through the 4 lists month by month (reduces practice effect)."""
    return WORD_LISTS[month_number % 4]


def answer_key(date, month_number):
    """The correct answers for a check-in on `date`, the patient's `month_number`-th check-in."""
    pres, vp = admin_on(date)[1:]
    return {
        "words": word_list_for(month_number),
        "month": MONTHS[date.month - 1], "day": date.day, "year": date.year,
        "weekday": WEEKDAYS[date.weekday()],
        "scissors": "scissors", "cactus": "cactus", "president": pres, "vp": vp,
    }


# ---------------------------------------------------------------- scorer

def score_answers(key, ans):
    """Grade raw answers against an answer key. Returns {"iword": 7, ...} for the 12 items."""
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


def score_checkin(date: str, month: int, answers: str) -> dict:
    """Grade one check-in's raw answers. Returns {"score_iword": 7, ...} for the 12 items.

    date:    check-in date, "YYYY-MM-DD" (sets today's date and the president for the answer key)
    month:   months since the patient's first check-in (picks which of the 4 word lists was used)
    answers: the raw answers as a JSON string
    """
    key = answer_key(dt.date.fromisoformat(date), int(month))
    return {f"score_{item}": v for item, v in score_answers(key, json.loads(answers)).items()}
