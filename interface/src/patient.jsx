import { useEffect, useState } from "react";
import { getNext, postCheckin } from "./api.js";
import { Spinner } from "./spinner.jsx";

const STEPS = ["words", "immediate", "date", "serial", "backwards", "scissors", "cactus", "president", "vp", "delayed"];
const SPOTS = [
  [-97, -189],
  [86, -189],
  [-69, -89],
  [108, -89],
  [-97, 11],
  [86, 11],
  [-69, 111],
  [108, 111],
  [-97, 211],
  [86, 211],
];
const DATE_FIELDS = [
  ["month", "Month", "9ch"],
  ["day", "Day", "5ch"],
  ["year", "Year", "6ch"],
  ["weekday", "Weekday", "10ch"],
];
const GUIDE = {
  words: "Read these once. You’ll be asked for them again.",
  immediate: "Type each word you remember. Enter adds it.",
  date: "What is today’s date? Enter moves to the next field.",
  serial: "Subtract 7 from the number shown. Do this five times.",
  backwards: "Count backwards from 20 to 11. Enter each number.",
  scissors: "What is this?",
  cactus: "What is this?",
  president: "Who is the president?",
  vp: "Who is the vice president?",
  delayed: "The words from the start. Enter each one you remember.",
};

export function Patient({ patientId, scales, onResult }) {
  const [round, setRound] = useState(0);
  const [words, setWords] = useState(null);
  const [offline, setOffline] = useState(false);
  const [step, setStep] = useState(0);
  const [entry, setEntry] = useState("");
  const [immediate, setImmediate] = useState([]);
  const [delayed, setDelayed] = useState([]);
  const [date, setDate] = useState({ month: "", day: "", year: "", weekday: "" });
  const [serial, setSerial] = useState([]);
  const [back, setBack] = useState([]);
  const [tries, setTries] = useState([]);
  const [names, setNames] = useState({ scissors: "", cactus: "", president: "", vp: "" });
  const [shake, setShake] = useState(false);
  const [busy, setBusy] = useState(false);
  const [failed, setFailed] = useState(false);
  const [result, setResult] = useState(null);
  const [dateField, setDateField] = useState("month");
  const [shifted, setShifted] = useState(false);

  useEffect(() => {
    let live = true;
    setWords(null);
    setOffline(false);
    getNext(patientId)
      .then((data) => live && setWords(data.words))
      .catch(() => live && setOffline(true));
    return () => {
      live = false;
    };
  }, [patientId, round]);

  useEffect(() => {
    const field = document.querySelector(".patient input");
    field?.focus();
    if (STEPS[step] === "date") setDateField("month");
    setShifted(false);
  }, [step, words, round]);

  const name = STEPS[step];

  function advance(skip) {
    if (busy) return;
    if (step >= STEPS.length) {
      restart();
      return;
    }
    if (name === "words") {
      setStep((value) => value + 1);
      return;
    }
    if (name === "immediate" || name === "delayed") {
      const list = name === "immediate" ? immediate : delayed;
      const setList = name === "immediate" ? setImmediate : setDelayed;
      const word = entry.trim();
      const next = word ? [...list, word] : list;
      if (word) {
        setList(next);
        setEntry("");
      }
      if (word && !skip) return;
      if (skip || !word) {
        if (!skip && !word) return;
        if (name === "delayed") submit(next);
        else setStep((value) => value + 1);
      }
      return;
    }
    if (name === "date") {
      if (!skip) {
        const fields = DATE_FIELDS.map(([key]) => key);
        const current = document.activeElement?.dataset?.field;
        const index = fields.indexOf(current);
        if (index >= 0 && index < fields.length - 1) {
          document.querySelector(`[data-field="${fields[index + 1]}"]`)?.focus();
          return;
        }
      }
      setStep((value) => value + 1);
      return;
    }
    if (name === "serial") {
      const number = Number.parseInt(entry, 10);
      if (Number.isFinite(number)) {
        const next = [...serial, number].slice(0, 5);
        setSerial(next);
        setEntry("");
        if (next.length >= 5) setStep((value) => value + 1);
        return;
      }
      if (skip) setStep((value) => value + 1);
      return;
    }
    if (name === "backwards") {
      const number = Number.parseInt(entry, 10);
      if (Number.isFinite(number) && !skip) {
        setBack((list) => [...list, number]);
        setEntry("");
        return;
      }
      if (Number.isFinite(number)) {
        submitBack([20, ...back, number]);
        return;
      }
      if (skip) submitBack([20, ...back]);
      return;
    }
    if (skip || entry !== undefined) {
      setStep((value) => value + 1);
    }
  }

  function submitBack(seq) {
    const right = seq.length === 10 && seq.every((number, i) => number === 20 - i);
    setEntry("");
    setBack([]);
    if (!right && tries.length === 0) {
      setTries([seq]);
      setShake(true);
      window.setTimeout(() => setShake(false), 480);
      return;
    }
    setTries((list) => [...list, seq]);
    setStep((value) => value + 1);
  }

  async function submit(delayedWords = delayed) {
    setBusy(true);
    setFailed(false);
    try {
      const data = await postCheckin({
        patient: patientId,
        immediate,
        delayed: delayedWords,
        date,
        serial7: serial,
        backwards: tries.length ? tries : [[]],
        scissors: names.scissors,
        cactus: names.cactus,
        president: names.president,
        vp: names.vp,
      });
      setResult(data.month);
      onResult(data.patient);
      setStep(STEPS.length);
    } catch {
      setFailed(true);
    } finally {
      setBusy(false);
    }
  }

  function restart() {
    setStep(0);
    setEntry("");
    setImmediate([]);
    setDelayed([]);
    setDate({ month: "", day: "", year: "", weekday: "" });
    setSerial([]);
    setBack([]);
    setTries([]);
    setNames({ scissors: "", cactus: "", president: "", vp: "" });
    setResult(null);
    setFailed(false);
    setDateField("month");
    setShifted(false);
    setRound((value) => value + 1);
  }

  function onKeyDown(event) {
    if (event.key === "Enter") {
      event.preventDefault();
      advance(false);
      return;
    }
    if (event.key !== "Backspace") return;
    if (event.target instanceof HTMLInputElement && event.target.value) return;
    if (name === "immediate" && immediate.length) {
      setImmediate((list) => list.slice(0, -1));
      return;
    }
    if (name === "delayed" && delayed.length) {
      setDelayed((list) => list.slice(0, -1));
      return;
    }
    if (name === "serial" && serial.length) {
      setSerial((list) => list.slice(0, -1));
      return;
    }
    if (name === "backwards" && back.length) {
      setBack((list) => list.slice(0, -1));
      return;
    }
    if (step > 0 && step < STEPS.length) setStep((value) => value - 1);
  }

  function popWord(list, setList, index) {
    setList(list.filter((_, i) => i !== index));
  }

  const keyboard = keyboardFor(name, dateField, words && step < STEPS.length);

  function erase() {
    if ((name === "immediate" || name === "delayed" || name === "serial" || name === "backwards") && entry) {
      setEntry((value) => value.slice(0, -1));
      return;
    }
    if (name === "date" && date[dateField]) {
      setDate((current) => ({ ...current, [dateField]: current[dateField].slice(0, -1) }));
      return;
    }
    if ((name === "scissors" || name === "cactus" || name === "president" || name === "vp") && names[name]) {
      setNames((current) => ({ ...current, [name]: current[name].slice(0, -1) }));
      return;
    }
    onKeyDown({ key: "Backspace", target: null, preventDefault() {} });
  }

  function write(key) {
    const char = shifted && /^[a-z]$/.test(key) ? key.toUpperCase() : key;
    if (shifted && /^[a-z]$/.test(key)) setShifted(false);
    if (name === "immediate" || name === "delayed") {
      setEntry((value) => value + char);
      return;
    }
    if (name === "serial") {
      setEntry((value) => (value + char).replace(/[^\d-]/g, "").slice(0, 4));
      return;
    }
    if (name === "backwards") {
      setEntry((value) => (value + char).replace(/[^\d-]/g, "").slice(0, 3));
      return;
    }
    if (name === "date") {
      const next = dateField === "day" || dateField === "year" ? char.replace(/[^\d]/g, "") : char;
      if (!next) return;
      setDate((current) => ({ ...current, [dateField]: current[dateField] + next }));
      return;
    }
    setNames((current) => ({ ...current, [name]: current[name] + char }));
  }

  function typeKey(key) {
    if (busy) return;
    if (key === "shift") {
      setShifted((value) => !value);
      return;
    }
    if (key === "enter") {
      advance(false);
      return;
    }
    if (key === "back") {
      erase();
      return;
    }
    write(key);
  }

  return (
    <div className="phone-wrap">
    <div className="phone">
    <section className="patient" onKeyDown={onKeyDown}>
      {words && (
        <div className="progress">
          {Array.from({ length: STEPS.length + 1 }, (_, i) => (
            <i key={i} className={i === Math.min(step, STEPS.length) ? "on" : ""} />
          ))}
        </div>
      )}
      <div className="stage">
        {words && step < STEPS.length && <p className="guide">{GUIDE[name]}</p>}
        {!words && (offline ? <button type="button" className="chip" onClick={() => setRound((value) => value + 1)}>Offline</button> : <Spinner />)}
        {words && name === "words" && (
          <div className="cloud" key="words">
            {words.map((word, i) => (
              <span className="word" key={word} style={{ "--x": `${SPOTS[i][0]}px`, "--y": `${SPOTS[i][1]}px`, "--i": i }}>
                {word}
              </span>
            ))}
          </div>
        )}
        {words && (name === "immediate" || name === "delayed") && (
          <div className="recall" key={name}>
            <div className="said">
              {(name === "immediate" ? immediate : delayed).map((word, i) => (
                <button
                  type="button"
                  className="word static"
                  key={`${word}-${i}`}
                  onClick={() => popWord(name === "immediate" ? immediate : delayed, name === "immediate" ? setImmediate : setDelayed, i)}
                >
                  {word}
                </button>
              ))}
            </div>
            <input
              aria-label="Word"
              value={entry}
              autoComplete="off"
              autoCorrect="off"
              spellCheck={false}
              onChange={(event) => setEntry(event.target.value)}
            />
          </div>
        )}
        {words && name === "date" && (
          <div className="date" key="date">
            {DATE_FIELDS.map(([key, placeholder, width]) => (
              <input
                key={key}
                data-field={key}
                aria-label={placeholder}
                placeholder={placeholder}
                style={{ width }}
                value={date[key]}
                autoComplete="off"
                spellCheck={false}
                onFocus={() => setDateField(key)}
                onChange={(event) => setDate((current) => ({ ...current, [key]: event.target.value }))}
              />
            ))}
          </div>
        )}
        {words && name === "serial" && (
          <div className="serial" key="serial">
            <div className="past">
              {(serial.length ? [100, ...serial.slice(0, -1)] : []).map((number, i) => (
                <span key={`${number}-${i}`}>{number}</span>
              ))}
            </div>
            <div className="anchor-line">
              <span className="anchor">{serial.at(-1) ?? 100}</span>
              <span className="op">− 7</span>
            </div>
            <input
              aria-label="Next number"
              inputMode="numeric"
              value={entry}
              onChange={(event) => setEntry(event.target.value.replace(/[^\d-]/g, "").slice(0, 4))}
            />
          </div>
        )}
        {words && name === "backwards" && (
          <div className={shake ? "back shake" : "back"} key="back">
            <div className="seq">
              <span className="given">20</span>
              {back.map((number, i) => (
                <span key={`${number}-${i}`}>{number}</span>
              ))}
            </div>
            <input
              aria-label="Next number"
              inputMode="numeric"
              value={entry}
              onChange={(event) => setEntry(event.target.value.replace(/[^\d-]/g, "").slice(0, 3))}
            />
          </div>
        )}
        {words && (name === "scissors" || name === "cactus") && (
          <div className="naming" key={name}>
            {name === "scissors" ? <Scissors /> : <Cactus />}
            <input
              aria-label={name}
              value={names[name]}
              autoComplete="off"
              autoCorrect="off"
              spellCheck={false}
              onChange={(event) => setNames((current) => ({ ...current, [name]: event.target.value }))}
            />
          </div>
        )}
        {words && (name === "president" || name === "vp") && (
          <div className="naming" key={name}>
            <div className="prompt">{name === "vp" ? "Vice president" : "President"}</div>
            <input
              aria-label={name === "vp" ? "Vice president" : "President"}
              value={names[name]}
              autoComplete="off"
              spellCheck={false}
              onChange={(event) => setNames((current) => ({ ...current, [name]: event.target.value }))}
            />
          </div>
        )}
        {words && step >= STEPS.length && result && (
          <div className="done" key="done">
            <div className="mark">
              {["memory", "orientation", "attention", "naming"].map((key) => (
                <i key={key} className={result[key] / scales[key] >= 0.5 ? "solid" : "ghost"} />
              ))}
            </div>
            <div className="caption">Recorded</div>
          </div>
        )}
      </div>
      {words && (
        <footer>
          {failed && <div className="fail">Try again</div>}
          <button
            type="button"
            className="next"
            aria-label={step >= STEPS.length ? "New check-in" : "Continue"}
            disabled={busy}
            onMouseDown={(event) => event.preventDefault()}
            onClick={() => advance(true)}
          >
            {busy ? <Spinner /> : <i />}
          </button>
        </footer>
      )}
      {keyboard && <Keyboard mode={keyboard} shifted={shifted} onKey={typeKey} />}
      <i className="home" aria-hidden="true" />
    </section>
    </div>
    </div>
  );
}

function keyboardFor(stepName, field, active) {
  if (!active) return null;
  if (stepName === "serial" || stepName === "backwards") return "number";
  if (stepName === "date") return field === "day" || field === "year" ? "number" : "letter";
  if (["immediate", "delayed", "scissors", "cactus", "president", "vp"].includes(stepName)) return "letter";
  return null;
}

const LETTERS = [
  ["q", "w", "e", "r", "t", "y", "u", "i", "o", "p"],
  ["a", "s", "d", "f", "g", "h", "j", "k", "l"],
  ["shift", "z", "x", "c", "v", "b", "n", "m", "back"],
  ["space", "enter"],
];
const NUMBERS = [
  ["1", "2", "3"],
  ["4", "5", "6"],
  ["7", "8", "9"],
  ["back", "0", "enter"],
];

function keyFace(key, shifted) {
  if (key === "back") return "⌫";
  if (key === "enter") return "⏎";
  if (key === "shift") return "⇧";
  if (key === "space") return "";
  return shifted ? key.toUpperCase() : key;
}

function Keyboard({ mode, shifted, onKey }) {
  const rows = mode === "number" ? NUMBERS : LETTERS;
  return (
    <div className={mode === "number" ? "keys num" : "keys"} onMouseDown={(event) => event.preventDefault()}>
      {rows.map((row) => (
        <div className="key-row" key={row.join("")}>
          {row.map((key) => (
            <button
              key={key}
              type="button"
              className={["shift", "back", "enter", "space"].includes(key) ? `key ${key}${key === "shift" && shifted ? " on" : ""}` : "key"}
              aria-label={key === "space" ? "space" : key === "back" ? "delete" : key === "enter" ? "return" : key}
              onClick={() => onKey(key)}
            >
              {keyFace(key, shifted)}
            </button>
          ))}
        </div>
      ))}
    </div>
  );
}

function Scissors() {
  return (
    <svg viewBox="0 0 64 64" aria-hidden="true">
      <circle cx="18" cy="16" r="7" />
      <circle cx="18" cy="48" r="7" />
      <path d="M23.5 20.5 L54 46" />
      <path d="M23.5 43.5 L54 18" />
    </svg>
  );
}

function Cactus() {
  return (
    <svg viewBox="0 0 64 80" aria-hidden="true">
      <path d="M32 74 V30" />
      <path d="M32 30 c0 -8 6 -14 6 -14 c4 0 8 4 8 9 c0 6 -4 8 -8 8" />
      <path d="M32 46 H22 c-6 0 -10 -4 -10 -10 v-8" />
      <path d="M22 28 c0 -5 4 -8 8 -8" />
      <path d="M32 40 h10 c6 0 10 -4 10 -10 V24" />
      <path d="M26 74 h12" />
    </svg>
  );
}
