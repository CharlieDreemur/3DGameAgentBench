"""Parse browser scripts and evaluated Plan fields without executing game code."""
from html.parser import HTMLParser
from pathlib import Path
import shutil
import subprocess


class _Scripts(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=False)
        self.units, self.current = [], None

    def handle_starttag(self, tag, attrs):
        if tag != 'script':
            return
        attrs = dict(attrs)
        kind = (attrs.get('type') or '').strip().lower()
        if 'src' not in attrs and kind in {'', 'module', 'text/javascript', 'application/javascript',
                                           'text/ecmascript', 'application/ecmascript'}:
            self.current = [kind == 'module', '']

    def handle_data(self, data):
        if self.current is not None:
            self.current[1] += data

    def handle_endtag(self, tag):
        if tag == 'script' and self.current is not None:
            self.units.append(tuple(self.current))
            self.current = None


def _units(path):
    text = path.read_text(encoding='utf-8-sig')
    if path.suffix.lower() != '.html':
        # .js can be imported as a module; its original browser binding is reviewed separately.
        return [(True, text)]
    parser = _Scripts()
    parser.feed(text)
    return parser.units


def _parse(node, unit):
    module, source = unit
    args = ['--check', '--input-type=module'] if module else ['-e',
        "const {Script}=require('node:vm');let s='';process.stdin.setEncoding('utf8');"
        "process.stdin.on('data',c=>s+=c);process.stdin.on('end',()=>{"
        "try{new Script(s);}catch(e){process.stderr.write(String(e));process.exitCode=1;}});"]
    result = subprocess.run([node, *args], input=source, text=True, capture_output=True, timeout=10)
    if not result.returncode:
        return None
    lines = result.stderr.splitlines()
    error = next((line for line in lines if line.startswith('SyntaxError:')), None)
    return '\n'.join(dict.fromkeys([lines[0], error])) if error else result.stderr[-2000:]


def _parse_evaluation(node, source):
    error = _parse(node, (False, source))
    if error is not None and _parse(node, (False, f'({source}\n)')) is not None:
        return error
    return None


def _batch_parse_evaluations(node, items):
    """Validate all Plan JS expressions in a single Node.js process to avoid per-field timeouts."""
    import json

    if not items:
        return []
    script = (
        "const {Script}=require('node:vm');"
        "let raw='';process.stdin.setEncoding('utf8');"
        "process.stdin.on('data',c=>raw+=c);"
        "process.stdin.on('end',()=>{"
        "const items=JSON.parse(raw);const errs=[];"
        "for(const it of items){"
        "try{new Script(it.src);}catch(e1){"
        "try{new Script('('+it.src+'\\n)');}catch(e2){"
        "errs.push({label:it.label,error:String(e1)});}}}"
        "process.stdout.write(JSON.stringify(errs));});"
    )
    payload = json.dumps([{"label": label, "src": src} for label, src in items])
    result = subprocess.run([node, "-e", script], input=payload, text=True, capture_output=True, timeout=30)
    if result.returncode:
        raise ValueError(f"JavaScript syntax checker failed: {(result.stderr or result.stdout)[-1000:]}")
    return json.loads(result.stdout or "[]")


def check_plan_javascript(plan, *, require_node=False):
    """Parse evaluated Plan fields without executing them or starting a browser."""
    node = shutil.which('node')
    if not node:
        if require_node:
            raise ValueError("Node.js is required for evaluated Plan JavaScript syntax validation")
        return
    items = []
    for scenario in plan.scenarios:
        expressions = [(name, getattr(scenario, name)) for name in (
            'boot_js', 'prepare_js', 'ready_js', 'observe_js', 'sample_observe_js')]
        expressions += [(f'actions[{index}].until_js', action.until_js)
                        for index, action in enumerate(scenario.actions)]
        for name, source in expressions:
            if source is not None:
                items.append((f'{scenario.id}.{name}', source))
    errors = _batch_parse_evaluations(node, items)
    if errors:
        first = errors[0]
        raise ValueError(f"{first['label']}: JavaScript syntax error: {first['error']}")


def check_inserted_javascript(original_root, game_root, paths):
    """Only attribute syntax failures newly introduced into previously parseable files."""
    node = shutil.which('node')
    if not node:
        return {'status': 'not_checked', 'reason': 'node unavailable', 'files': []}
    records = []
    for name in dict.fromkeys(paths):
        before, after = _units(Path(original_root) / name), _units(Path(game_root) / name)
        baseline_errors = [error for unit in before if (error := _parse(node, unit))]
        if baseline_errors:
            records.append({'path': name, 'status': 'original_not_parseable', 'errors': baseline_errors})
            continue  # Do not blame the adapter for pre-existing game/parser incompatibility.
        for index, unit in enumerate(after):
            if error := _parse(node, unit):
                raise ValueError(f'generated adapter JavaScript syntax error in {name}, script {index + 1}; '
                                 f'original parsed successfully: {error}')
        records.append({'path': name, 'status': 'parsed', 'script_count': len(after)})
    return {'status': 'checked', 'files': records}


# Reads that look inert but mutate state in three.js and friends. A reviewer cannot be expected
# to know every one, so the host flags them instead of leaving purity to the model's memory.
SIDE_EFFECTFUL_READS = {
    'getWorldDirection': 'updates the object quaternion/matrix world',
    'getWorldPosition': 'updates matrix world before reporting',
    'getWorldQuaternion': 'updates matrix world before reporting',
    'getWorldScale': 'updates matrix world before reporting',
    'updateMatrixWorld': 'writes transforms',
    'updateMatrix': 'writes the local matrix',
    'getMatrixWorld': 'may force a matrix update',
}
WRITE_MARKERS = (
    'localStorage.', 'sessionStorage.', 'document.cookie', '.dispatchEvent(', 'window.location',
    'document.body.appendChild', 'document.head.appendChild', '.removeChild(',
)

_EVIDENCE_READ_FIELDS = ('boot_js', 'ready_js', 'observe_js', 'sample_observe_js')


def readonly_violations(plan) -> list[dict]:
    """Flag declared read-only expressions that are known to mutate state.

    This is a host-side, deterministic check with a deliberately small rule set: it never
    proves purity, it only names reads that are known to write. Each finding is advisory data
    for the audit and for the withhold decision, not a silent rewrite.
    """
    findings = []
    for scenario in plan.scenarios:
        expressions = [(name, getattr(scenario, name)) for name in _EVIDENCE_READ_FIELDS]
        expressions += [(f'actions[{index}].until_js', action.until_js)
                        for index, action in enumerate(scenario.actions)]
        for name, source in expressions:
            if not isinstance(source, str):
                continue
            for method, why in SIDE_EFFECTFUL_READS.items():
                if f'.{method}(' in source:
                    findings.append({'scenario_id': scenario.id, 'field': name, 'kind': 'mutating_read',
                                     'token': method, 'reason': why})
            for marker in WRITE_MARKERS:
                if marker in source:
                    findings.append({'scenario_id': scenario.id, 'field': name, 'kind': 'write',
                                     'token': marker, 'reason': 'writes browser or page state from a read expression'})
    return findings
