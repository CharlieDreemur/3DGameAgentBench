"""Independent single-attempt judgments of one frozen native evidence capture."""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import shutil

from app.services.atomic_scene import atomic_cases
from app.services.scene_harness import InvalidAttempt, _judge_scene_attempt, invoke_json, write_json
from app.services.scene_recovery import _file_hashes, validate_completed_capture


def _code_hashes():
    root = Path(__file__).parent
    return {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in root.rglob('*.py')}


def _lower_bound(successes, total, alpha=.05):
    """One-sided exact binomial bound, only for disjoint repeat pairs per case."""
    if not successes or not total:
        return 0.0
    lo, hi = 0.0, 1.0
    for _ in range(60):
        p = (lo + hi) / 2
        tail = sum(math.comb(total, k) * p**k * (1-p)**(total-k)
                   for k in range(successes, total + 1))
        if tail < alpha:
            lo = p
        else:
            hi = p
    return lo


def _agreement(states):
    pairs = [(states[i], states[j]) for i in range(len(states)) for j in range(i + 1, len(states))]
    disjoint = list(zip(states[::2], states[1::2]))
    valid = lambda pair: pair[0] == pair[1] and pair[0] in {'PASS', 'FAIL'}
    successes = sum(valid(pair) for pair in disjoint)
    return {'states': states, 'state_counts': dict(Counter(states)),
            'all_pair_count_descriptive': len(pairs),
            'all_state_agreement_descriptive': sum(a == b for a, b in pairs) / len(pairs) if pairs else None,
            'valid_pf_agreement_descriptive': sum(valid(pair) for pair in pairs) / len(pairs) if pairs else None,
            'pf_flip_pairs_descriptive': sum({a, b} == {'PASS', 'FAIL'} for a, b in pairs),
            'disjoint_pair_count': len(disjoint), 'disjoint_valid_pf_agreements': successes,
            'per_case_one_sided_95_lower_bound': _lower_bound(successes, len(disjoint))}


def summarize_repeats(expected, runs):
    """Keep the frozen denominator and failures; never pool correlated atoms for a CI."""
    keys = [(c['criterion_id'], c['atom_id'], c['case_id']) for c in expected]
    maps = []
    for run in runs:
        rows = {}
        if run['status'] == 'judged':
            for parent in run['results']:
                for row in parent.get('diagnostics', []):
                    key = (row.get('criterion_id'), row.get('atom_id'), row.get('case_id'))
                    if key in keys:
                        if key in rows:
                            raise InvalidAttempt('duplicate case in repeated judgment')
                        rows[key] = row['status']
        maps.append(rows)
    cases, atoms = [], defaultdict(list)
    for key in keys:
        states = [rows.get(key, 'NOT_SCORED' if run['status'] == 'judged' else 'RUN_ERROR')
                  for rows, run in zip(maps, runs, strict=True)]
        cases.append({'criterion_id': key[0], 'atom_id': key[1], 'case_id': key[2], **_agreement(states)})
        atoms[key[:2]].append(states)
    atom_rows = []
    for key, case_states in atoms.items():
        complete = [all(states[i] in {'PASS', 'FAIL'} for states in case_states) for i in range(len(runs))]
        atom_rows.append({'criterion_id': key[0], 'atom_id': key[1], 'case_count': len(case_states),
                          'all_cases_decided_by_run': complete})
    return {'mode': 'fixed_evidence_single_attempt_judgment', 'planned_runs': len(runs),
            'run_status_counts': dict(Counter(r['status'] for r in runs)), 'cases': cases, 'atoms': atom_rows,
            'accuracy_assessed': False, 'full_pipeline_repeatability_assessed': False,
            'notice': 'UNKNOWN, missing cases and run errors do not count as valid PASS/FAIL agreement. '
                      'All-pairs rates are descriptive. Bounds use disjoint run pairs separately for each '
                      'case under independent identical conditions; cases within a run are correlated. '
                      'No pooled or simultaneous 95% guarantee, accuracy claim, or ranking approval is implied.'}


async def repeat_judgment(source_attempt, destination, *, repeats=3, timeout=1500, harness_id=None, model_call=invoke_json):
    if type(repeats) is not int or not 2 <= repeats <= 200:
        raise ValueError('repeats must be between 2 and 200; default 3 is a diagnostic pilot')
    original, destination = Path(source_attempt).resolve(), Path(destination).resolve()
    if destination.is_relative_to(original):
        raise ValueError('repeat output must be outside the original evidence')
    request = json.loads((original / 'request.json').read_text())
    spec = request['rubric_specification']
    judge_harness = request['judge_harness'] if harness_id is None else harness_id
    condition = {'source_judge_harness': request['judge_harness'],
                 'judge_harness': judge_harness,
                 'source_progress_harness': request['progress_harness'],
                 'condition_matches_capture': judge_harness == request['judge_harness']}
    plan, proof = validate_completed_capture(original, source=original / 'source',
        entry=request['entry'], criteria=request['criteria'], prompt=request['task_prompt'],
        rubric_specification=spec, harness_id=request['judge_harness'],
        progress_harness=request['progress_harness'], record_video=False)
    expected = atomic_cases(spec)
    if not expected or not plan.scenarios:
        raise InvalidAttempt('repeat pilot needs actual atomic cases and captured native scenarios')
    # Copy evidence only: no old judgments, scores, repair history files or rejected attempts.
    names = ['request.json', 'plan.json', 'runtime.json', 'review.json', 'review-request.json',
             'interventions.json', 'cleanup.json', 'blocked-adapter.json', 'source', 'game', 'screenshots']
    names = [name for name in names if (original / name).exists()]
    selected = {k: v for k, v in proof['source_file_sha256'].items()
                if any(k == name or k.startswith(name + '/') for name in names)}
    destination.mkdir(parents=True, exist_ok=False)
    code_hashes = _code_hashes()
    write_json(destination / 'experiment.json', {'mode': 'fixed_evidence', 'repeats': repeats,
        'harness': judge_harness, **condition, 'rubric_specification_sha256': proof['rubric_specification_sha256'],
        'evidence': proof, 'copied_evidence_sha256': selected, 'evaluator_sha256': code_hashes,
        'baseline_result_used_as_ground_truth': False, 'host_judgment_attempts_per_repeat': 1})
    runs = []

    async def emit(*args):
        pass

    for index in range(1, repeats + 1):
        if _file_hashes(original) != proof['source_file_sha256']:
            raise InvalidAttempt('original evidence changed before repeated judgment')
        if _code_hashes() != code_hashes:
            raise InvalidAttempt('evaluator changed during repeated judgment')
        work = destination / f'repeat-{index:03d}'
        work.mkdir()
        for name in names:
            source = original / name
            if source.is_dir():
                shutil.copytree(source, work / name)
            else:
                shutil.copy2(source, work / name)
        if _file_hashes(work) != selected:
            raise InvalidAttempt('copied evidence differs from frozen capture')
        run = {'repeat': index, 'status': 'judged', 'directory': work.name, **condition}
        try:
            results, metadata = await _judge_scene_attempt(work=work, source=original / 'source', plan=plan,
                criteria=request['criteria'], rubric_specification=spec,
                source_hashes=proof['source_sha256'], game_hashes=proof['game_sha256'],
                harness_id=judge_harness, progress_harness=request['progress_harness'],
                timeout=timeout, model_call=model_call, number=index, emit=emit,
                max_judgment_attempts=1, independent_repeats=1, strict_validation=True)
            result_path = work / 'result.json'
            write_json(result_path, {**json.loads(result_path.read_text()), **condition})
            run.update(results=results, metadata={**metadata, **condition})
        except Exception as error:
            run.update(status='run_error', error=f'{type(error).__name__}: {error}')
        if _file_hashes(original) != proof['source_file_sha256']:
            raise InvalidAttempt('original evidence changed during repeated judgment')
        if _code_hashes() != code_hashes:
            raise InvalidAttempt('evaluator changed during repeated judgment')
        runs.append(run)
        write_json(work / 'repeat.json', run)
        write_json(destination / 'runs.json', runs)
        report = summarize_repeats(expected, runs)
        report.update(condition)
        report['planned_runs'] = repeats
        report['completed_runs'] = len(runs)
        report['unresolved_requirements'] = [
            {'criterion_id': parent['criterion_id'], **row}
            for parent in spec['detailed_rubrics']['rubrics'] for row in parent.get('unresolved', [])]
        write_json(destination / 'report.json', report)
    return report
