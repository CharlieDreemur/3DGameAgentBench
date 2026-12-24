"""Attach auditable rubric links to screenshots without changing judge artifacts."""
import json
import re


def _screenshot_names(result):
    if isinstance(result, dict):
        if isinstance(result.get("path"), str):
            yield result["path"].replace("\\", "/").rsplit("/", 1)[-1]
        for value in result.values():
            yield from _screenshot_names(value)
    elif isinstance(result, list):
        for value in result:
            yield from _screenshot_names(value)


def annotate_screenshots(screenshots, commands, criteria):
    ids = [c["id"] for c in criteria]
    captures = {}
    for index, command in enumerate(commands):
        if command.get("cmd") not in {"screenshot", "play_sequence"}:
            continue
        for name in set(_screenshot_names(command.get("result"))):
            # A reused filename contains only the last capture, not every prior image.
            captures[name] = (index, command, captures.get(name, (None, None, 0))[2] + 1)

    annotated = []
    for screenshot in screenshots:
        shot = dict(screenshot)
        index, command, count = captures.get(shot["name"], (None, {}, 0))
        recorded_ids = command.get("criteria") or []
        marked = [cid for cid in ids if isinstance(recorded_ids, list) and cid in recorded_ids]
        global_mark = len(ids) > 1 and len(marked) == len(ids)
        named = [cid for cid in ids if re.match(r"^" + re.escape(cid) + r"(?=[_. -]|$)", shot["name"])]
        if marked and not global_mark:
            linked, source = marked, "judge_mark"
        elif named:
            # A literal filename ID is a labelled fallback, not a judge-confirmed mapping.
            linked, source = [max(named, key=len)], "filename_id"
        else:
            linked, source = [], "global_mark" if global_mark else "unassigned"
        shot.update(criterion_ids=linked, association_source=source, command_index=index,
                    t_ms=command.get("t_ms"), capture_count=count)
        annotated.append(shot)
    return sorted(annotated, key=lambda s: (s["t_ms"] is not None, s["t_ms"] or 0, s["name"]))


def calibration_evidence_groups(specification, parent_ids, max_size):
    """Plan related batches; never infer shared execution or verdicts from IDs.

    An explicit shared execution ID is a candidate for joint planning. The scene
    planner/reviewer must compare every frozen contract before sharing a run.
    Otherwise only identical acquisition routes link parents. Every parent and
    all its atoms remain in the selected specification, including unmatched ones.
    """
    parents = {row['criterion_id']: row
               for row in specification['detailed_rubrics']['rubrics']}
    groups, common_ids, common_routes = [], [], []
    for cid in parent_ids:
        shared_ids, routes = set(), {}
        for atom in parents[cid]['atoms']:
            shared = atom.get('shared_execution_id')
            if shared:
                shared_ids.add(shared)
            contract = atom['contract']
            route = {key: contract[key] for key in
                     ('target', 'conditions', 'input_or_trigger', 'observation', 'cases')}
            routes[json.dumps(route, sort_keys=True, ensure_ascii=False)] = route
        candidates = [i for i, group in enumerate(groups)
                      if len(group['parent_ids']) < max_size]
        match = next((i for i in candidates if common_ids[i] & shared_ids), None)
        basis = 'shared_execution_candidate'
        if match is None:
            match = next((i for i in candidates if common_routes[i] & routes.keys()), None)
            basis = 'identical_acquisition_route'
        if match is None:
            match = len(groups)
            groups.append({'parent_ids': [cid], 'basis': 'isolated'})
            common_ids.append(shared_ids)
            common_routes.append(set(routes))
        else:
            groups[match]['parent_ids'].append(cid)
            groups[match]['basis'] = basis
            common_ids[match] &= shared_ids
            common_routes[match] &= routes.keys()
        group = groups[match]
        group['acquisition_routes'] = [routes[key] for key in sorted(common_routes[match])]
        group['shared_execution_candidates'] = [
            {'shared_execution_id': shared,
             'atoms': [{'parent_id': parent_id, 'atom_id': atom['id']}
                       for parent_id in group['parent_ids']
                       for atom in parents[parent_id]['atoms']
                       if atom.get('shared_execution_id') == shared]}
            for shared in sorted(common_ids[match])]
        group['policy'] = ('Planning candidates only; compare all frozen contracts before sharing '
                           'a scenario. No atom/case or verdict is omitted or shared by this plan.')
    return groups
