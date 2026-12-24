"""Opt-in, fixed read-only data observations at page rAF callback boundaries.

No game API or state is wrapped or replaced. The observer owns a private JSHandle
closure only. This is evidence at observer callbacks, not every physics update,
every game rAF callback, or a trusted video/render-completion channel.
"""
from __future__ import annotations

import hashlib
import json
import math
import re


SOURCE = "page_raf_readonly_data_v1"
FRAME_STATE_JS = r"""paths => {
  const frames = [];
  const origin = performance.timeOrigin;
  const started = performance.now();
  let active = true, truncated = false, ticket, last = null;
  function read(path) {
    let value = window;
    for (const key of ['__arena_state', ...path.split('.')]) {
      if (value === null || !['object', 'function'].includes(typeof value))
        throw new Error('non_object_path');
      const d = Object.getOwnPropertyDescriptor(value, key);
      if (!d) throw new Error('missing_data_property');
      if (!Object.prototype.hasOwnProperty.call(d, 'value')) throw new Error('accessor_not_read');
      value = d.value;
    }
    return value;
  }
  function clone(value, seen, budget, depth = 0) {
    if (--budget.remaining < 0 || depth > 8) throw new Error('data_size_limit');
    if (value === null || ['string', 'boolean'].includes(typeof value)) return value;
    if (typeof value === 'number') {
      if (!Number.isFinite(value)) throw new Error('non_finite_data');
      return value;
    }
    if (typeof value !== 'object') throw new Error('non_json_data');
    const proto = Object.getPrototypeOf(value);
    if (!Array.isArray(value) && proto !== Object.prototype && proto !== null)
      throw new Error('non_plain_data');
    if (seen.has(value)) throw new Error('cyclic_data');
    seen.add(value);
    const out = Array.isArray(value) ? [] : {};
    for (const key of Object.keys(value)) {
      if (['__proto__', 'prototype', 'constructor'].includes(key)) throw new Error('unsafe_data_key');
      const d = Object.getOwnPropertyDescriptor(value, key);
      if (!d || !Object.prototype.hasOwnProperty.call(d, 'value')) throw new Error('accessor_not_read');
      out[key] = clone(d.value, seen, budget, depth + 1);
    }
    seen.delete(value);
    return out;
  }
  function tick(rafTimestamp) {
    if (!active) return;
    if (frames.length >= 4096) { truncated = true; active = false; return; }
    const state = {}, errors = {};
    const budget = {remaining: 512};
    for (const path of paths) {
      try { state[path] = clone(read(path), new Set(), budget); }
      catch (error) { errors[path] = error.message; }
    }
    frames.push({frame_index: frames.length, state, read_errors: errors,
      page_clock: {time_origin_ms: origin, now_ms: performance.now(), raf_timestamp_ms: rafTimestamp},
      gap_ms: last === null ? null : rafTimestamp - last,
      visibility_state: document.visibilityState});
    last = rafTimestamp;
    ticket = requestAnimationFrame(tick);
  }
  ticket = requestAnimationFrame(tick);
  return {stop() {
    active = false;
    cancelAnimationFrame(ticket);
    return {frames, time_origin_ms: origin, page_start_ms: started,
      page_end_ms: performance.now(), truncated};
  }};
}"""
SOURCE_SHA256 = hashlib.sha256(FRAME_STATE_JS.encode()).hexdigest()


FRAME_STATE_PREFLIGHT_JS = r"""paths => {
  function descriptor(d) {
    if (!d) return {kind: 'missing'};
    const data = Object.prototype.hasOwnProperty.call(d, 'value');
    return {kind: data ? 'data' : 'accessor', configurable: d.configurable,
      enumerable: d.enumerable, ...(data ? {writable: d.writable} : {})};
  }
  const root = Object.getOwnPropertyDescriptor(window, '__arena_state');
  const records = paths.map(path => {
    let value = window;
    const descriptors = [];
    for (const key of ['__arena_state', ...path.split('.')]) {
      if (value === null || !['object', 'function'].includes(typeof value))
        return {path, descriptors, failed_at: key, error: 'non_object_path'};
      const d = key === '__arena_state' && descriptors.length === 0
        ? root : Object.getOwnPropertyDescriptor(value, key);
      descriptors.push({key, ...descriptor(d)});
      if (!d) return {path, descriptors, failed_at: key, error: 'missing_data_property'};
      if (!Object.prototype.hasOwnProperty.call(d, 'value'))
        return {path, descriptors, failed_at: key, error: 'accessor_not_read'};
      value = d.value;
    }
    return {path, descriptors, failed_at: null, error: null};
  });
  return {source: 'page_raf_readonly_data_preflight_v1', paths,
    root_descriptor: descriptor(root), records,
    page_clock: {time_origin_ms: performance.timeOrigin, now_ms: performance.now()}};
}"""
FRAME_STATE_PREFLIGHT_SHA256 = hashlib.sha256(FRAME_STATE_PREFLIGHT_JS.encode()).hexdigest()


def permanently_unavailable_root(preflight):
    """Only an immutable root accessor proves this data-only route unavailable.

    Missing/configurable properties and nested failures may change during play.
    A successful descriptor walk is not proof of cloneability or frame coverage.
    """
    root = preflight.get("root_descriptor", {})
    return root.get("kind") == "accessor" and root.get("configurable") is False


def fingerprint(value):
    text = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(text.encode()).hexdigest()


def validate_paths(paths):
    if not isinstance(paths, list) or not 1 <= len(paths) <= 64 or len(set(paths)) != len(paths):
        raise ValueError("frame_state_paths needs 1..64 unique data paths")
    for path in paths:
        if (not isinstance(path, str) or len(path) > 200
                or not re.fullmatch(r"[A-Za-z_$][A-Za-z0-9_$]*(?:\.[A-Za-z0-9_$]+)*", path)
                or any(key in {"__proto__", "constructor", "prototype"} for key in path.split("."))):
            raise ValueError("frame_state_paths must be data-only paths below window.__arena_state")
    return paths


def captured_frames(capture, action_index, host_interval):
    """Retain page clocks; host bounds enclose collection, not per-frame dispatch."""
    samples = []
    for frame in capture["frames"]:
        samples.append({"stage": "sample", "action_index": action_index,
            "t_ms": round(host_interval["host_end"]["monotonic_ms"]),
            "state": frame["state"], "source": SOURCE, "coverage_scope": "render_frame",
            "frame_index": frame["frame_index"], "page_clock": frame["page_clock"],
            "gap_ms": frame["gap_ms"], "read_errors": frame["read_errors"],
            "visibility_state": frame["visibility_state"],
            "capture": {"observation": host_interval,
                        "host_bounds_scope": "whole_collection_not_individual_frame"}})
    clocks = [sample["page_clock"]["now_ms"] for sample in samples]
    return samples, {
        "action_index": action_index, "source": SOURCE, "source_sha256": SOURCE_SHA256,
        "coverage_scope": "render_frame", "time_origin_ms": capture["time_origin_ms"],
        "page_start_ms": capture["page_start_ms"], "page_end_ms": capture["page_end_ms"],
        "start_to_first_observation_ms": clocks[0] - capture["page_start_ms"] if clocks else None,
        "last_observation_to_stop_ms": capture["page_end_ms"] - clocks[-1] if clocks else None,
        "max_raf_gap_ms": max((s["gap_ms"] for s in samples[1:]), default=None),
        "truncated": capture["truncated"], "samples_sha256": fingerprint(samples),
        "host_capture": host_interval,
        "limitation": "One read at each scheduled observer rAF callback; callback order is not a render-completion barrier. No physics-substep, between-callback, image, navigation, or background-frame coverage is asserted.",
    }


def validate_capture(collection, samples, paths):
    """Check provenance/coverage consistency without inventing a sampling tolerance."""
    validate_paths(paths)
    if (collection.get("source") != SOURCE or collection.get("source_sha256") != SOURCE_SHA256
            or collection.get("coverage_scope") != "render_frame"
            or collection.get("paths") != paths
            or collection.get("samples_sha256") != fingerprint(samples)):
        raise ValueError("frame observation source/paths/hash changed")
    def finite(value):
        return type(value) in (int, float) and math.isfinite(value)
    start, end, origin = (collection.get(key) for key in ("page_start_ms", "page_end_ms", "time_origin_ms"))
    if not all(finite(x) for x in (start, end, origin)) or start > end:
        raise ValueError("frame observation has invalid page-clock bounds")
    if type(collection.get("truncated")) is not bool:
        raise ValueError("frame observation lacks a truncation record")
    previous = None
    clocks, gaps = [], []
    for index, sample in enumerate(samples):
        clock = sample.get("page_clock", {})
        stamp, raf = clock.get("now_ms"), clock.get("raf_timestamp_ms")
        if (sample.get("source") != SOURCE or sample.get("coverage_scope") != "render_frame"
                or sample.get("frame_index") != index or clock.get("time_origin_ms") != origin
                or not all(finite(x) for x in (stamp, raf)) or not start <= stamp <= end
                or (previous is not None and raf <= previous)):
            raise ValueError("frame observation clock/index/coverage changed")
        expected_gap = None if previous is None else raf - previous
        if sample.get("gap_ms") != expected_gap:
            raise ValueError("frame observation gap changed")
        if (set(sample.get("state", {})) | set(sample.get("read_errors", {}))) != set(paths):
            raise ValueError("frame observation omitted a selected data path")
        if set(sample["state"]) & set(sample["read_errors"]):
            raise ValueError("frame observation claimed both data and read failure")
        if sample.get("visibility_state") not in {"visible", "hidden", "prerender"}:
            raise ValueError("frame observation lacks document visibility")
        if sample.get("capture", {}).get("host_bounds_scope") != "whole_collection_not_individual_frame":
            raise ValueError("frame observation mislabels host capture timing")
        clocks.append(stamp)
        if expected_gap is not None:
            gaps.append(expected_gap)
        previous = raf
    expected = {
        "start_to_first_observation_ms": clocks[0] - start if clocks else None,
        "last_observation_to_stop_ms": end - clocks[-1] if clocks else None,
        "max_raf_gap_ms": max(gaps, default=None),
    }
    if any(collection.get(key) != value for key, value in expected.items()):
        raise ValueError("frame observation coverage summary changed")
