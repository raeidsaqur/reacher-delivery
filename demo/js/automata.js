export function advance(task, state, events, signal) {
  const accept = task === "Switch" ? 5 : Number(task.at(-1));
  if (state >= accept) return state;
  if (signal && task === "Switch" && (state === 0 || state === 2)) state++;
  const touches = events.replace(/d[0-3]/g, "");
  if (!touches) return state;
  if (task === "Switch") {
    return "rrbyg"[state] === touches ? [2, 3, 4, 4, 5][state] : 6;
  }
  return "rgby"[state] === touches ? state + 1 : accept + 1;
}

export function joints([a, b]) {
  a /= 1e6;
  b /= 1e6;
  const x = .1 * Math.cos(a), y = .1 * Math.sin(a);
  return [[x, y], [x + .11 * Math.cos(a+b), y + .11 * Math.sin(a+b)]];
}
