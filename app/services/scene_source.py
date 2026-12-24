"""Lossless source sharing and conservative, nonexecuting Node tool recognition."""
import hashlib
import json
from pathlib import Path, PurePosixPath
import re


def share_embedded_source_files(sources):
    """Share complete JS/CSS bytes found in retained HTML, before any asset projection."""
    containers = {path: text.encode("utf-8") for path, text in sources.items()
                  if PurePosixPath(str(path)).suffix.lower() in {".html", ".htm"}}
    projected, references = dict(sources), []
    for path, text in sources.items():
        if PurePosixPath(str(path)).suffix.lower() not in {".js", ".mjs", ".css"} or not text:
            continue
        content = text.encode("utf-8")
        for container, raw in containers.items():
            offset = raw.find(content)
            if offset < 0:
                continue
            references.append({"path": str(path), "container": str(container),
                               "byte_offset": offset, "byte_length": len(content),
                               "sha256": hashlib.sha256(content).hexdigest(),
                               "container_sha256": hashlib.sha256(raw).hexdigest()})
            del projected[path]
            break
    metadata = {"encoding": "lossless_embedded_file_bytes_v1", "references": references,
                "notice": "Each referenced file is an exact complete UTF-8 byte slice of its "
                          "retained HTML container, with zero-based original byte_offset and "
                          "byte_length. Its source and hash identity remain distinct. Offsets "
                          "apply to original disk bytes BEFORE engine/base64 projections or "
                          "line labels. This sharing is reversible from the original container; "
                          "separate asset/library omissions are not reversible from prompt text. "
                          "Exact quotes still visible in the container may cite the aliased "
                          "original path and its source_file_sha256. Do not quote omitted text "
                          "or treat container line numbers as the aliased file's line numbers."}
    if not references or sum(map(len, sources.values())) <= (
            sum(map(len, projected.values())) + len(json.dumps(metadata, ensure_ascii=False))):
        return sources, None
    return projected, metadata


def restore_embedded_source_files(sources, metadata):
    """Restore shared text from UNPROJECTED containers, checking all byte identities."""
    if metadata is None:
        return sources
    result = dict(sources)
    try:
        if metadata["encoding"] != "lossless_embedded_file_bytes_v1":
            raise ValueError("unsupported embedded source encoding")
        for record in metadata["references"]:
            path, container = record["path"], record["container"]
            offset, length = record["byte_offset"], record["byte_length"]
            if (path in result or container not in sources or path == container
                    or PurePosixPath(container).suffix.lower() not in {".html", ".htm"}
                    or type(offset) is not int or type(length) is not int or offset < 0 or length <= 0):
                raise ValueError("invalid embedded source alias")
            raw = sources[container].encode("utf-8")
            content = raw[offset:offset + length]
            if (offset + length > len(raw)
                    or hashlib.sha256(raw).hexdigest() != record["container_sha256"]
                    or hashlib.sha256(content).hexdigest() != record["sha256"]):
                raise ValueError("embedded source alias does not match original bytes")
            result[path] = content.decode("utf-8")
    except (KeyError, TypeError, AttributeError, UnicodeError) as error:
        raise ValueError("malformed embedded source alias") from error
    return result


def remove_source_display_labels(material):
    """Remove generated per-line display prefixes only; retain every source character."""
    metadata = material.get("source_line_references", {})
    if metadata.get("encoding") != "original_lines_v1":
        return material
    sources = dict(material["source_files"])
    for path, count in metadata["line_counts"].items():
        lines = sources[path].splitlines(keepends=True)
        if len(lines) != count or any(not line.startswith(f"{i}|") for i, line in enumerate(lines, 1)):
            raise ValueError("source display labels do not match their declared lines")
        sources[path] = "".join(line[len(f"{i}|"):] for i, line in enumerate(lines, 1))
    return {**material, "source_files": sources, "source_line_references": {
        **metadata, "encoding": "original_lines_without_display_labels_v1",
        "notice": "Listed files contain complete original text without generated N| display prefixes. "
                  "Original one-based line numbers and source_file_sha256 still apply. Exact source "
                  "quotes may be used when a line range cannot be established. Other files remain "
                  "separately projected and cannot use original line references."}}


def verified_vendor_manifest():
    return json.loads(Path(__file__).with_name("scene_vendor_manifest.json").read_text(encoding="utf-8"))


REPOSITORY_ENGINES = ("authoring_module/arena_authoring/vendor/three/build/three.core.min.js",
                      "authoring_module/arena_authoring/vendor/three/build/three.module.min.js")
ENGINE_SLICE_MIN_CHARACTERS = 65_536
_SLICE_ANCHOR_CHARACTERS = 64


def repository_engines():
    root = Path(__file__).resolve().parents[2]
    engines = []
    for relative in REPOSITORY_ENGINES:
        if (root / relative).is_file():
            raw = (root / relative).read_bytes()
            engines.append((relative, hashlib.sha256(raw).hexdigest(), raw.decode("utf-8")))
    return engines


def _common_length(text, start, reference, reference_start, direction):
    """Exact common run length after (direction 1) or before (direction -1) both positions."""
    if direction > 0:
        limit = min(len(text) - start, len(reference) - reference_start)
        same = lambda n: text[start:start + n] == reference[reference_start:reference_start + n]
    else:
        limit = min(start, reference_start)
        same = lambda n: text[start - n:start] == reference[reference_start - n:reference_start]
    low, high = 0, 1
    while high <= limit and same(high):
        low, high = high, high * 2
    high = min(high, limit + 1)
    while high - low > 1:
        middle = (low + high) // 2
        low, high = (middle, high) if same(middle) else (low, middle)
    return low


def verbatim_engine_runs(text, reference):
    """Maximal runs of at least ENGINE_SLICE_MIN_CHARACTERS copied verbatim from reference.

    Anchors are spaced so every such run contains one complete anchor; each anchor hit is
    then extended exactly in both directions. Returns (start, end, reference_start) tuples.
    """
    width = _SLICE_ANCHOR_CHARACTERS
    runs = set()
    for anchor in range(0, len(reference) - width + 1, ENGINE_SLICE_MIN_CHARACTERS - width + 1):
        window = reference[anchor:anchor + width]
        position = text.find(window)
        while position >= 0:
            if not any(start <= position < end and start - origin == position - anchor
                       for start, end, origin in runs):
                before = _common_length(text, position, reference, anchor, -1)
                end = position + _common_length(text, position, reference, anchor, 1)
                if end - (position - before) >= ENGINE_SLICE_MIN_CHARACTERS:
                    runs.add((position - before, end, anchor - before))
            position = text.find(window, position + 1)
    return runs


def project_verified_library_regions(sources):
    """Replace only complete independently verified regions; custom changes stay explicit."""
    manifest = verified_vendor_manifest()
    engines = repository_engines()
    candidates = manifest["embedded_regions"] + manifest["derived_regions"]
    context_matches = {}
    for record in manifest["derived_regions"]:
        custom = record.get("visible_customizations", {})
        if "retained_runtime_source" in custom:
            runtime = custom["retained_runtime_source"]
            matched = (hashlib.sha256(runtime.encode("utf-8")).hexdigest()
                       == custom["retained_runtime_source_sha256"]
                       and any(runtime in text for text in sources.values()))
            context_matches.setdefault(record["package"], []).append(matched)
    projected, records = {}, []
    for path, original in sources.items():
        matches = []
        for record in candidates:
            if ("visible_customizations" in record
                    and not all(context_matches.get(record["package"], []))):
                continue
            position = 0
            while (offset := original.find(record["candidate_prefix"], position)) >= 0:
                end = offset + record["characters"]
                position = offset + 1
                region = original[offset:end]
                raw = region.encode("utf-8")
                if (len(raw) != record["bytes"] or not region.endswith(record["candidate_suffix"])
                        or hashlib.sha256(raw).hexdigest() != record["sha256"]):
                    continue
                marker = f"__ARENA_VERIFIED_LIBRARY_SHA256_{record['sha256']}__"
                proof = {"path": str(path), "byte_offset": len(original[:offset].encode("utf-8")),
                         "byte_length": len(raw), "sha256": record["sha256"], "marker": marker,
                         "reference": record["reference"], "verification": record["verification"],
                         "package": record["package"]}
                if "visible_customizations" in record:
                    proof["visible_customizations"] = record["visible_customizations"]
                if "build" in record:
                    proof.update(build=record["build"], inputs=record["inputs"], notice=record["notice"])
                matches.append((offset, end, marker, proof))
        runs = sorted(((start, end, origin, engine) for engine in engines
                       for start, end, origin in verbatim_engine_runs(original, engine[2])),
                      key=lambda item: (item[0] - item[1], item[0], item[3][0]))
        for start, end, origin, (reference, reference_sha256, reference_text) in runs:
            if any(start < other_end and other_start < end for other_start, other_end, _, _ in matches):
                continue
            raw = original[start:end].encode("utf-8")
            digest = hashlib.sha256(raw).hexdigest()
            marker = f"__ARENA_VERIFIED_LIBRARY_SHA256_{digest}__"
            matches.append((start, end, marker, {
                "path": str(path), "byte_offset": len(original[:start].encode("utf-8")),
                "byte_length": len(raw), "sha256": digest, "marker": marker,
                "reference": reference, "verification": "exact_repository_engine_slice",
                "reference_sha256": reference_sha256,
                "reference_byte_offset": len(reference_text[:origin].encode("utf-8")),
                "notice": "These bytes are an exact contiguous copy of the repository engine file at "
                          "reference_byte_offset. Every character outside the marker, including glue "
                          "code and edits between copies, remains visible."}))
        previous, pieces = 0, []
        for offset, end, marker, proof in sorted(matches, key=lambda item: item[0]):
            if offset < previous:
                raise ValueError("verified library regions overlap")
            pieces.extend((original[previous:offset], marker))
            previous = end
            records.append(proof)
        projected[path] = "".join([*pieces, original[previous:]])
    return projected, records


_LEADING_TRIVIA = re.compile(r"(?:\s+|//[^\r\n]*(?:\r?\n|$)|/\*[\s\S]*?\*/)+")
_NODE_DEPENDENCIES = {
    "fs", "fs/promises", "path", "child_process", "os", "http", "https", "net",
    "tls", "worker_threads", "module", "url", "playwright", "playwright-core", "@playwright/test",
}
_BINDING = r"(?:[A-Za-z_$][\w$]*|\{[\s\w$,:]+\})"
_INITIAL_REQUIRE = re.compile(
    r"(?:const|let|var)\s+" + _BINDING + r"""\s*=\s*require\s*\(\s*(['"])([^'"\r\n]+)\1\s*\)""")
_INITIAL_IMPORT = re.compile(
    r"""import\s+(?:(?:[\w$*,{}\s]+)\s+from\s+)?(['"])([^'"\r\n]+)\1""")


def is_offline_node_tool(text):
    """Recognize only an unconditional first dependency declaration, never source snippets.

    Unknown syntax, guarded compatibility loaders, shadowed require and code preceded
    by browser execution remain supplied. No artifact code or build script is run.
    """
    if text.startswith("#!"):
        text = text.partition("\n")[2]
    text = text.lstrip("\ufeff")
    while True:
        trivia = _LEADING_TRIVIA.match(text)
        if trivia:
            text = text[trivia.end():]
            continue
        directive = re.match(r"""(['"])use strict\1\s*;""", text)
        if directive:
            text = text[directive.end():]
            continue
        break
    match = _INITIAL_IMPORT.match(text)
    if match is None:
        if re.search(r"\b(?:function|class|var|let|const)\s+require\b", text):
            return False
        match = _INITIAL_REQUIRE.match(text)
    if match is None:
        return False
    dependency = match.group(2)
    return dependency.removeprefix("node:") in _NODE_DEPENDENCIES
