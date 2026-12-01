import { useEffect, useLayoutEffect, useRef, useState } from "react";
import { useLerp, useLerpList } from "./motion.js";

const DOMAINS = [
  ["memory", "Memory"],
  ["orientation", "Orientation"],
  ["attention", "Attention"],
  ["naming", "Naming"],
];

const PAD_LEFT = 46;
const PAD_RIGHT = 18;
const PAD_TOP = 28;
const PAD_BOTTOM = 32;

export function Clinician({ patients, patient, scales, onSelect, onReview }) {
  const months = patient.months;
  const [seen, setSeen] = useState(patient.id);
  const [raw, setRaw] = useState(months.length - 1);
  const atEnd = useRef(true);

  if (seen !== patient.id) {
    setSeen(patient.id);
    setRaw(months.length - 1);
    atEnd.current = true;
  }

  const index = Math.max(0, Math.min(raw, months.length - 1));
  const shown = useLerp(index, 140);
  const cursor = Math.max(0, Math.min(months.length - 1, Math.round(shown)));
  const month = months[cursor];

  function choose(next) {
    const clamped = Math.max(0, Math.min(months.length - 1, next));
    atEnd.current = clamped === months.length - 1;
    setRaw(clamped);
  }

  useEffect(() => {
    if (atEnd.current) setRaw(patient.months.length - 1);
  }, [patient.months.length]);

  const length = useRef(months.length);
  length.current = months.length;

  useEffect(() => {
    function onKey(event) {
      if (event.target instanceof HTMLInputElement || event.target instanceof HTMLTextAreaElement) return;
      if (event.key !== "ArrowRight" && event.key !== "ArrowLeft") return;
      const dir = event.key === "ArrowRight" ? 1 : -1;
      setRaw((current) => {
        const clamped = Math.max(0, Math.min(length.current - 1, current + dir));
        atEnd.current = clamped === length.current - 1;
        return clamped;
      });
    }
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  const bases = Object.fromEntries(DOMAINS.map(([key]) => [key, opening(months, key)]));
  const drifts = DOMAINS.map(([key]) => drift(month[key], bases[key], scales[key]));
  const live = useLerpList(drifts, 520);

  return (
    <section className="clinician">
      <aside className="rail" aria-label="Patients">
        {patients.map((item) => {
          const last = item.months[item.months.length - 1];
          const age = Number(last.date.slice(0, 4)) - item.birth_year;
          const open = item.months.some((visit) => visit.flag && !visit.review);
          return (
            <button
              key={item.id}
              type="button"
              className={item.id === patient.id ? "person on" : "person"}
              aria-pressed={item.id === patient.id}
              onClick={() => onSelect(item.id)}
            >
              <span className="person-id">
                {open && <i className="dot" />}
                {item.id}
              </span>
              <span className="person-meta">
                {age} · {item.sex}
              </span>
            </button>
          );
        })}
      </aside>
      <Record patient={patient} month={month} months={months} />
      <div className="main">
        <Chart months={months} scales={scales} shown={shown} onPick={choose} />
        <Meters month={month} live={live} scales={scales} bases={bases} />
        <div className="review">
          {month.flag || month.review ? (
            ["confirm", "dismiss"].map((verdict) => (
              <button
                key={verdict}
                type="button"
                className={month.review === verdict ? "chip on" : "chip"}
                onClick={() => onReview(month.month, verdict)}
              >
                {verdict}
              </button>
            ))
          ) : null}
        </div>
      </div>
      <Ledger months={months} scales={scales} cursor={cursor} onPick={choose} />
    </section>
  );
}

function Record({ patient, month, months }) {
  const age = Number(month.date.slice(0, 4)) - patient.birth_year;
  const flagged = months.filter((item) => item.flag).length;
  const first = months[0].date.slice(0, 4);
  const last = months[months.length - 1].date.slice(0, 4);
  return (
    <div className="record">
      <div>
        <div className="pid">{patient.id}</div>
        <p className="facts">
          Born {patient.birth_year} · {patient.sex} · {patient.education}
        </p>
      </div>
      <p className="facts end">
        Age {age} at this visit
        <span>
          {months.length} visits · {flagged} flagged · {first}–{last}
        </span>
      </p>
    </div>
  );
}

function Ledger({ months, scales, cursor, onPick }) {
  const list = useRef(null);

  useEffect(() => {
    const box = list.current;
    const row = box?.querySelector(`[data-i="${cursor}"]`);
    if (!box || !row) return;
    const top = row.offsetTop;
    const bottom = top + row.offsetHeight;
    if (top < box.scrollTop) box.scrollTop = Math.max(0, top - 32);
    else if (bottom > box.scrollTop + box.clientHeight) box.scrollTop = bottom - box.clientHeight;
  }, [cursor]);

  return (
    <div className="ledger" ref={list}>
      <div className="vhead">
        <span>Date</span>
        <span>Score</span>
        <span>Mem</span>
        <span>Ori</span>
        <span>Att</span>
        <span>Nam</span>
        <span>Status</span>
      </div>
      {[...months.keys()].reverse().map((i) => {
        const item = months[i];
        return (
          <button
            key={item.month}
            type="button"
            data-i={i}
            className={i === cursor ? "visit on" : "visit"}
            aria-current={i === cursor ? "true" : undefined}
            onClick={() => onPick(i)}
          >
            <span>{fullDate(item.date)}</span>
            <span>
              {item.total}
              <i>/{scales.total}</i>
            </span>
            {DOMAINS.map(([key]) => (
              <span key={key}>{item[key]}</span>
            ))}
            <span className={item.flag && !item.review ? "hot" : ""}>{visitStatus(item)}</span>
          </button>
        );
      })}
    </div>
  );
}

function Chart({ months, scales, shown, onPick }) {
  const ref = useRef(null);
  const [size, setSize] = useState({ w: 0, h: 0 });

  useLayoutEffect(() => {
    const el = ref.current;
    if (!el) return;
    const measure = () => setSize({ w: el.clientWidth, h: el.clientHeight });
    measure();
    const observer = new ResizeObserver(measure);
    observer.observe(el);
    return () => observer.disconnect();
  }, []);

  const { w, h } = size;
  const pts = w ? months.map((item, i) => [xOf(i, months.length, w), yOf(item.total, scales.total, h)]) : [];
  const cursor = Math.max(0, Math.min(months.length - 1, Math.round(shown)));
  const [cx, cy] = pts.length ? pointAt(pts, shown) : [0, 0];
  const month = months[cursor];
  const when = label(month.date);
  const years = yearTicks(months, w);

  function pick(event) {
    const box = event.currentTarget.getBoundingClientRect();
    const t = (event.clientX - box.left - PAD_LEFT) / (box.width - PAD_LEFT - PAD_RIGHT);
    onPick(Math.round(Math.min(1, Math.max(0, t)) * (months.length - 1)));
  }

  const nodes = nodeIndexes(months.length).filter((i) => Math.abs(i - shown) > 1.2);

  return (
    <div className="chart" ref={ref}>
      {w > 0 && (
        <svg
          key={`${months[0].date}:${months[months.length - 1].date}:${months.length}`}
          viewBox={`0 0 ${w} ${h}`}
          onPointerDown={(event) => {
            event.currentTarget.setPointerCapture(event.pointerId);
            pick(event);
          }}
          onPointerMove={(event) => {
            if (event.currentTarget.hasPointerCapture(event.pointerId)) pick(event);
          }}
        >
          <text className="axis-name" x={PAD_LEFT} y={15}>
            Score
          </text>
          {yTicks(scales.total).map((value) => {
            const y = yOf(value, scales.total, h);
            return (
              <g key={value}>
                <line className="grid-y" x1={PAD_LEFT} x2={w - PAD_RIGHT} y1={y} y2={y} />
                <text className="axis" x={PAD_LEFT - 8} y={y + 3} textAnchor="end">
                  {value}
                </text>
              </g>
            );
          })}
          {years.map((tick) => (
            <line
              key={tick.i}
              className="grid"
              x1={pts[tick.i][0]}
              x2={pts[tick.i][0]}
              y1={PAD_TOP}
              y2={h - PAD_BOTTOM}
            />
          ))}
          {confirmedRuns(months).map(([start, end]) => (
            <path
              key={`${start}-${end}`}
              className="shade"
              d={area(pts.slice(Math.max(0, start - 1), end + 2), h - PAD_BOTTOM)}
            />
          ))}
          <path className="line" d={smoothLine(pts)} pathLength="1" />
          <line className="hair" x1={cx} x2={cx} y1={PAD_TOP - 6} y2={h - PAD_BOTTOM} />
          {nodes.map((i) => (
            <circle key={i} className="node" cx={pts[i][0]} cy={pts[i][1]} r="3.4" />
          ))}
          <circle className={discClass(month)} cx={cx} cy={cy} r="11" />
          <circle className="active" cx={cx} cy={cy} r="6.5" />
          <text className="when" x={cx} y={cy > 46 ? cy - 18 : cy + 24} textAnchor={anchor(cx, w)}>
            {when} · {month.total}
          </text>
          {years.map((tick) => (
            <text
              key={tick.year}
              className={tick.year === month.date.slice(0, 4) ? "year on" : "year"}
              x={pts[tick.i][0]}
              y={h - 8}
              textAnchor="middle"
            >
              {tick.year}
            </text>
          ))}
        </svg>
      )}
    </div>
  );
}

const TRACK = 132;
const DOT = 12;

function Meters({ month, live, scales, bases }) {
  const mid = TRACK / 2;
  return (
    <div className="meters">
      {DOMAINS.map(([key, name], i) => {
        const delta = Math.round(month[key] - bases[key]);
        const top = markTop(live[i]);
        const center = top + DOT / 2;
        return (
          <div className="domain" key={key}>
            <span className="dname">{name}</span>
            <div className="track" style={{ height: TRACK }}>
              <i className="notch" />
              <i
                className="travel"
                style={{ top: Math.min(mid, center), height: Math.max(1, Math.abs(center - mid)) }}
              />
              <i className="mark" style={{ top }} />
            </div>
            <span className="dscore">
              {month[key]}
              <i>/{scales[key]}</i>
            </span>
            <span className="ddelta">{delta > 0 ? `+${delta}` : delta} vs start</span>
          </div>
        );
      })}
    </div>
  );
}

function opening(months, key) {
  const n = Math.min(6, months.length);
  let sum = 0;
  for (let i = 0; i < n; i++) sum += months[i][key];
  return sum / n;
}

function drift(score, base, max) {
  const span = Math.max(base, max - base, 1);
  return Math.max(-1, Math.min(1, (score - base) / span));
}

function markTop(value) {
  const pad = 8;
  return pad + ((1 - value) / 2) * (TRACK - pad * 2) - DOT / 2;
}

function xOf(i, n, width) {
  if (n < 2) return (PAD_LEFT + width - PAD_RIGHT) / 2;
  return PAD_LEFT + (i / (n - 1)) * (width - PAD_LEFT - PAD_RIGHT);
}

function yTicks(max) {
  return [max, Math.round(max / 2), 0];
}

function yOf(total, max, height) {
  const top = PAD_TOP;
  const bottom = height - PAD_BOTTOM;
  return bottom - (total / max) * (bottom - top);
}

function pointAt(pts, t) {
  if (t >= pts.length - 1) return pts[pts.length - 1];
  const i = Math.max(0, Math.floor(t));
  const f = t - i;
  return [pts[i][0] + (pts[i + 1][0] - pts[i][0]) * f, pts[i][1] + (pts[i + 1][1] - pts[i][1]) * f];
}

function smoothLine(pts) {
  if (!pts.length) return "";
  let d = `M ${pts[0][0].toFixed(2)} ${pts[0][1].toFixed(2)}`;
  for (let i = 0; i < pts.length - 1; i++) {
    const p0 = pts[i - 1] || pts[i];
    const p1 = pts[i];
    const p2 = pts[i + 1];
    const p3 = pts[i + 2] || p2;
    const c1x = p1[0] + (p2[0] - p0[0]) / 6;
    const c1y = p1[1] + (p2[1] - p0[1]) / 6;
    const c2x = p2[0] - (p3[0] - p1[0]) / 6;
    const c2y = p2[1] - (p3[1] - p1[1]) / 6;
    d += ` C ${c1x.toFixed(2)} ${c1y.toFixed(2)}, ${c2x.toFixed(2)} ${c2y.toFixed(2)}, ${p2[0].toFixed(2)} ${p2[1].toFixed(2)}`;
  }
  return d;
}

function discClass(month) {
  if (!month.flag) return "back";
  if (month.review === "confirm") return "back flag confirmed";
  if (!month.review) return "back flag pulse";
  return "back flag";
}

function confirmedRuns(months) {
  const runs = [];
  let start = null;
  months.forEach((month, i) => {
    const on = month.flag && month.review === "confirm";
    if (on && start === null) start = i;
    if (!on && start !== null) {
      runs.push([start, i - 1]);
      start = null;
    }
  });
  if (start !== null) runs.push([start, months.length - 1]);
  return runs;
}

function area(pts, base) {
  if (pts.length < 2) return "";
  const last = pts[pts.length - 1];
  return `${smoothLine(pts)} L ${last[0].toFixed(2)} ${base} L ${pts[0][0].toFixed(2)} ${base} Z`;
}

function nodeIndexes(n) {
  if (n < 2) return [0];
  const count = Math.min(9, n);
  return Array.from({ length: count }, (_, i) => Math.round((i * (n - 1)) / (count - 1)));
}

function yearTicks(months, width) {
  if (!width) return [];
  const ticks = [];
  months.forEach((month, i) => {
    const year = month.date.slice(0, 4);
    if (!ticks.length || ticks[ticks.length - 1].year !== year) ticks.push({ year, i });
  });
  const kept = [];
  for (const tick of ticks) {
    const x = xOf(tick.i, months.length, width);
    if (kept.length && x - kept[kept.length - 1].x < 48) continue;
    kept.push({ ...tick, x });
  }
  return kept;
}

function label(iso) {
  const date = new Date(`${iso}T00:00:00`);
  return date.toLocaleDateString("en-US", { month: "short", year: "numeric" });
}

function fullDate(iso) {
  const date = new Date(`${iso}T00:00:00`);
  return date.toLocaleDateString("en-US", { month: "short", day: "numeric", year: "numeric" });
}

function visitStatus(month) {
  if (month.review === "confirm") return "Confirmed";
  if (month.review === "dismiss") return "Dismissed";
  if (month.flag) return "Flagged";
  return "Clear";
}

function anchor(x, width) {
  if (x < 72) return "start";
  if (x > width - 72) return "end";
  return "middle";
}
