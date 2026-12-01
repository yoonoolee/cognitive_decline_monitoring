import { useEffect, useRef, useState } from "react";

function reduced() {
  return window.matchMedia("(prefers-reduced-motion: reduce)").matches;
}

export function useLerp(target, ms) {
  const [value, setValue] = useState(target);
  const current = useRef(target);

  useEffect(() => {
    const from = current.current;
    if (from === target || reduced()) {
      current.current = target;
      setValue(target);
      return;
    }
    const start = performance.now();
    let frame = 0;
    const tick = (now) => {
      const t = Math.min(1, (now - start) / ms);
      const eased = 1 - (1 - t) ** 3;
      const next = from + (target - from) * eased;
      current.current = next;
      setValue(next);
      if (t < 1) frame = requestAnimationFrame(tick);
    };
    frame = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(frame);
  }, [target, ms]);

  return value;
}

export function useLerpList(targets, ms) {
  const [value, setValue] = useState(targets);
  const current = useRef(targets);
  const key = targets.join(",");

  useEffect(() => {
    const to = targets;
    const from = current.current;
    const same = from.length === to.length && from.every((n, i) => n === to[i]);
    if (same || reduced()) {
      current.current = to;
      setValue(to);
      return;
    }
    const start = performance.now();
    let frame = 0;
    const tick = (now) => {
      const t = Math.min(1, (now - start) / ms);
      const eased = 1 - (1 - t) ** 3;
      const next = to.map((n, i) => (from[i] ?? n) + (n - (from[i] ?? n)) * eased);
      current.current = next;
      setValue(next);
      if (t < 1) frame = requestAnimationFrame(tick);
    };
    frame = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(frame);
  }, [key, ms]);

  return value;
}
