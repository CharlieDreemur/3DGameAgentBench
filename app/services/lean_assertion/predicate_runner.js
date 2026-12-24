// Evaluate an LLM-written predicate over collected observations, in Node, without a browser.
// argv: none. stdin: {"kind":"a_b"|"run", "expr": "...", "a":.., "b":.., "S":.., "trace":[..]}
let src = '';
process.stdin.on('data', c => src += c);
process.stdin.on('end', () => {
  let payload;
  try { payload = JSON.parse(src); } catch (e) {
    process.stdout.write(JSON.stringify({ok: false, err: 'bad payload: ' + String(e).slice(0, 120)}));
    return;
  }
  const {kind, expr} = payload;
  const call = (value) => (typeof value === 'function' ? value : () => value);
  try {
    if (kind === 'a_b') {
      const cmp = call(new Function('return (' + expr + ')')());
      process.stdout.write(JSON.stringify({ok: true, value: cmp(payload.a, payload.b) === true}));
    } else {
      const run = call(new Function('return (' + expr + ')')());
      process.stdout.write(JSON.stringify({ok: true, value: run(payload.S, payload.trace) === true}));
    }
  } catch (e) {
    process.stdout.write(JSON.stringify({ok: false, err: String(e).slice(0, 200)}));
  }
});
