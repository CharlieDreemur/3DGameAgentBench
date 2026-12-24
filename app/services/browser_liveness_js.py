"""Browser liveness checks and DOM diagnostics."""
from __future__ import annotations

# Injected before any page script runs, so the counters see the app's very first frame.
PROBE_INIT_SCRIPT = r"""
(() => {
  const s = {frames: 0, drawCalls: 0, errors: [],
             audio: {context_created: 0, nodes_started: 0, node_types: {}}};
  try { Object.defineProperty(window, '__arena_probe', {value: s, enumerable: false}); }
  catch (e) { window.__arena_probe = s; }

  const raf = window.requestAnimationFrame && window.requestAnimationFrame.bind(window);
  if (raf) window.requestAnimationFrame = function (cb) {
    return raf(function (t) { s.frames++; return cb(t); });
  };

  const patchGL = function (proto) {
    if (!proto) return;
    ['drawArrays', 'drawElements', 'drawArraysInstanced', 'drawElementsInstanced'].forEach(function (m) {
      const orig = proto[m];
      if (typeof orig === 'function') proto[m] = function () { s.drawCalls++; return orig.apply(this, arguments); };
    });
  };
  patchGL(window.WebGLRenderingContext && WebGLRenderingContext.prototype);
  patchGL(window.WebGL2RenderingContext && WebGL2RenderingContext.prototype);
  const ctx2d = window.CanvasRenderingContext2D && CanvasRenderingContext2D.prototype;
  if (ctx2d) {
    ['fillRect', 'strokeRect', 'fillText', 'strokeText', 'drawImage', 'fill', 'stroke'].forEach(function (m) {
      const orig = ctx2d[m];
      if (typeof orig === 'function') ctx2d[m] = function () { s.drawCalls++; return orig.apply(this, arguments); };
    });
  }

  try {
    const AC = window.AudioContext || window.webkitAudioContext;
    if (AC) {
      const Wrapped = function () {
        const ctx = new AC(...arguments);
        s.audio.context_created++;
        try { Object.defineProperty(s.audio, '_ctx', {value: ctx, enumerable: false, configurable: true}); } catch (e) {}
        return ctx;
      };
      Wrapped.prototype = AC.prototype;
      window.AudioContext = Wrapped;
      if (window.webkitAudioContext) window.webkitAudioContext = Wrapped;
    }
    const bump = function (name) { s.audio.nodes_started++; s.audio.node_types[name] = (s.audio.node_types[name] || 0) + 1; };
    const sched = window.AudioScheduledSourceNode && AudioScheduledSourceNode.prototype;
    if (sched && typeof sched.start === 'function') {
      const os = sched.start;
      sched.start = function () { bump((this.constructor && this.constructor.name) || 'AudioNode'); return os.apply(this, arguments); };
    }
    const media = window.HTMLMediaElement && HTMLMediaElement.prototype;
    if (media && typeof media.play === 'function') {
      const op = media.play;
      media.play = function () { bump('HTMLMediaElement'); return op.apply(this, arguments); };
    }
  } catch (e) {}

  window.addEventListener('error', function (e) {
    if (s.errors.length < 20) s.errors.push('[onerror] ' + String((e && (e.message || e.error)) || e).slice(0, 300));
  });
  window.addEventListener('unhandledrejection', function (e) {
    if (s.errors.length < 20) s.errors.push('[unhandledrejection] ' + String(e && e.reason).slice(0, 300));
  });
})();
"""

PROBE_READ_JS = """() => {
  const s = window.__arena_probe;
  if (!s) return null;
  let ctx_state = null;
  try { ctx_state = s.audio && s.audio._ctx ? s.audio._ctx.state : null; } catch (e) {}
  return {
    frames: s.frames | 0,
    draw_calls: s.drawCalls | 0,
    errors: (s.errors || []).slice(0, 20),
    audio: {
      context_created: s.audio.context_created | 0,
      context_state: ctx_state,
      nodes_started: s.audio.nodes_started | 0,
      node_types: Object.assign({}, s.audio.node_types),
    },
  };
}"""

DOM_DIAG_JS = r"""() => {
  const out = {error_lines: [], blocking_overlay: null, overlay_candidates: [], visible_text_head: []};
  const body = document.body;
  if (!body) return out;
  const lines = (body.innerText || '').slice(0, 20000).split('\n').map(l => l.trim()).filter(Boolean);
  out.visible_text_head = lines.slice(0, 10).map(l => l.slice(0, 160));
  const errRx = /(error|exception|failed|failure|cannot read|is not a (constructor|function)|is not defined|undefined is not|traceback|加载失败|错误)/i;
  out.error_lines = lines.filter(l => errRx.test(l)).slice(0, 10).map(l => l.slice(0, 240));
  const stuckRx = /(loading|initializ|please wait|加载|载入|error|failed)/i;
  const vw = Math.max(1, innerWidth * innerHeight);
  for (const el of body.querySelectorAll('*')) {
    const tag = el.tagName;
    if (tag === 'CANVAS' || tag === 'SCRIPT' || tag === 'STYLE' || tag === 'LINK') continue;
    const cs = getComputedStyle(el);
    if (cs.display === 'none' || cs.visibility === 'hidden' || parseFloat(cs.opacity || '1') < 0.5) continue;
    if (cs.position !== 'fixed' && cs.position !== 'absolute') continue;
    const r = el.getBoundingClientRect();
    const cov = (r.width * r.height) / vw;
    if (cov < 0.25) continue;
    const text = (el.innerText || '').trim();
    if (!text) continue;
    const bg = cs.backgroundColor || '';
    const transparent = bg === 'transparent' || /rgba\(\s*\d+\s*,\s*\d+\s*,\s*\d+\s*,\s*0(\.0+)?\s*\)/.test(bg);
    const rec = {tag: tag.toLowerCase(), id: el.id || null, coverage_pct: Math.round(cov * 100),
                 pointer_events: cs.pointerEvents, transparent_bg: transparent,
                 text: text.slice(0, 300)};
    const blocking = (!transparent && cs.pointerEvents !== 'none' && cov >= 0.45) ||
                     (stuckRx.test(text) && cov >= 0.25 && !transparent);
    if (blocking) {
      if (!out.blocking_overlay || rec.coverage_pct > out.blocking_overlay.coverage_pct) out.blocking_overlay = rec;
    } else if (out.overlay_candidates.length < 2) {
      out.overlay_candidates.push(rec);
    }
  }
  return out;
}"""
