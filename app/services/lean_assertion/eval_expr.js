([expr, argName, arg]) => {
  const S = window.__arena_state;
  const shape = v => ({ok: true, v: v === true,
    raw: v === undefined ? 'undefined' : (typeof v === 'object' ? JSON.stringify(v).slice(0, 200) : String(v))});
  const mk = (src) => { try { return new Function('S', src); } catch (e) { return null; } };
  let lastErr = null;
  if (argName) {
    const f = mk('return (' + expr + ')');
    if (f) {
      let fn;
      try { fn = f(S); } catch (e) { lastErr = 'arg-arrow: ' + String(e).slice(0, 160); }
      if (typeof fn === 'function') {
        try {
          const v = fn(arg);
          if (v !== undefined) { const r = shape(v); r.how = 'arg-arrow'; return r; }
          return {ok: false, err: 'arg-arrow: returned undefined'};
        } catch (e) {
          return {ok: false, err: 'arg-arrow: ' + String(e).slice(0, 160)};
        }
      }
    }
  }
  const a = mk('return (' + expr + '\n);');
  if (a) {
    try {
      const v = a(S);
      if (typeof v === 'function') {
        try {
          const called = v();
          if (called !== undefined) { const r = shape(called); r.how = 'arrow'; return r; }
          return {ok: false, err: 'arrow: returned undefined'};
        } catch (e) {
          return {ok: false, err: 'arrow: ' + String(e).slice(0, 160)};
        }
      }
      if (v !== undefined) { const r = shape(v); r.how = 'expr'; return r; }
    } catch (e) {
      lastErr = 'expr: ' + String(e).slice(0, 160);
    }
  }
  const b = mk('return (function(){' + expr + '\n}).call(null);');
  if (b) {
    try {
      const v = b(S);
      if (typeof v !== 'function' && v !== undefined) { const r = shape(v); r.how = 'body'; return r; }
    } catch (e) {
      lastErr = 'body: ' + String(e).slice(0, 160);
    }
  }
  return {ok: false, err: lastErr || 'no value'};
}
