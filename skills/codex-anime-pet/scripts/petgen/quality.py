"""Explicit coverage gates, file-backed evidence, and local invalidation.

This ledger records checks conducted elsewhere. It does not infer visual or
native success from a built model, and it does not modify a project/job store.
"""
import copy
from collections.abc import Mapping

from .motion import DEFAULT_ACTION_IDS, is_motion_action
from .project import sha256
from .windows_paths import is_file, resolve


STATES = ('passed', 'failed', 'unrun', 'blocked')
GATES = ('structure', 'visual', 'native', 'installed')


def create_ledger(outfits, *, revision, actions=None,
                  reachable_edges=None, source_hashes=None):
    """Create explicit denominators; edges are {outfit,from,to} objects.

    Actions may be a shared iterable or an outfit-to-actions mapping. Omitted
    actions use the default motion library. Each outfit has 16 directions.
    Omitted edges use the controller registry for each outfit; explicitly
    supplied edges remain the caller's contract.
    """
    outfits = list(outfits)
    if (not outfits or any(not isinstance(value, str) or not value for value in outfits)
            or len(set(outfits)) != len(outfits)):
        raise ValueError('Unique nonempty outfits required')
    if isinstance(actions, Mapping):
        if actions.keys() != set(outfits):
            raise ValueError('Per-outfit actions must cover exactly the declared outfits')
        actions_by_outfit = {outfit: list(actions[outfit]) for outfit in outfits}
    else:
        shared_actions = list(DEFAULT_ACTION_IDS if actions is None else actions)
        actions_by_outfit = dict.fromkeys(outfits, shared_actions)
    for outfit, covered_actions in actions_by_outfit.items():
        if (not covered_actions
                or any(not isinstance(action, str) or not action for action in covered_actions)
                or len(set(covered_actions)) != len(covered_actions)):
            raise ValueError(f'Unique nonempty actions required for outfit {outfit}')
    if not isinstance(revision, str) or not revision:
        raise ValueError('Nonempty build revision required')
    if reachable_edges is None:
        from .transitions import reachable_edges as controller_edges
        reachable_edges = []
        for outfit, covered_actions in actions_by_outfit.items():
            executable = [action for action in covered_actions if is_motion_action(action)]
            reachable_edges.extend(
                {'outfit': outfit, 'from': edge['fromAction'], 'to': edge['toAction']}
                for edge in controller_edges(executable)['reachableEdges'])
    items = {}

    def add(identity, category, outfit, dependencies, **metadata):
        if identity in items:
            raise ValueError('Duplicate quality item: '+identity)
        items[identity] = dict(category=category, outfit=outfit,
                               dependencies=dependencies, **metadata)

    for outfit in outfits:
        model = f'model:{outfit}'
        add(model, 'models', outfit, [], sourceHash=(source_hashes or {}).get(outfit))
        for action in actions_by_outfit[outfit]:
            add(f'action:{outfit}:{action}', 'actions', outfit, [model], action=action)
        for direction in range(16):
            add(f'direction:{outfit}:{direction}', 'directions', outfit, [model], direction=direction)
    for edge in reachable_edges:
        if not isinstance(edge, dict) or edge.get('outfit') not in outfits:
            raise ValueError('Each reachable edge requires a known outfit')
        outfit, source, target = edge['outfit'], edge.get('from'), edge.get('to')
        if source not in actions_by_outfit[outfit] or target not in actions_by_outfit[outfit]:
            raise ValueError('Reachable edges must reference covered actions of their outfit')
        add(f'transition:{outfit}:{source}->{target}', 'transitions', outfit,
            [f'action:{outfit}:{source}', f'action:{outfit}:{target}'],
            source=source, target=target)
    gates = {f'{identity}/{gate}': dict(item=identity, gate=gate, status='unrun', evidence=[])
             for identity in items for gate in GATES}
    return dict(schema='petgen-quality-v1', revision=revision, items=items,
                gates=gates, userAccepted=dict(status='unrun', evidence=[]))


def record_evidence(ledger, gate_id, status, *, evidence=(), revision, note=''):
    """Return a new ledger after hashing real evidence files.

    A sequence of gate IDs shares one reviewed case and its evidence.
    ``gate_id='userAccepted'`` records the separate acceptance decision; the
    evidence should be a saved user decision rather than a generated claim.
    Passed/failed records require files; blocked may use a concrete note.
    Consumers must still inspect the files: their existence proves provenance,
    not the substantive correctness of a passed visual judgment.
    """
    if revision != ledger['revision']:
        raise ValueError('Evidence revision differs from the quality ledger')
    if status not in STATES:
        raise ValueError('Unknown quality status')
    gate_ids = (gate_id,) if isinstance(gate_id, str) else tuple(gate_id)
    if not gate_ids or len(set(gate_ids)) != len(gate_ids):
        raise ValueError('Select one or more distinct quality gates')
    if 'userAccepted' in gate_ids and len(gate_ids) != 1:
        raise ValueError('Record the user acceptance decision on its own')
    for identity in gate_ids:
        if identity == 'userAccepted':
            continue
        if identity not in ledger['gates']:
            raise ValueError('Unknown quality gate: '+str(identity))
        if status == 'passed' and ledger['gates'][identity].get('capabilityUnavailable'):
            raise ValueError('Cannot pass a quality gate for an unavailable action: '+identity)
    artifacts = []
    for path in evidence:
        path = resolve(path)
        if not is_file(path):
            raise ValueError('Evidence file does not exist: '+str(path))
        artifacts.append(dict(path=str(path), sha256=sha256(path)))
    if status in ('passed', 'failed') and not artifacts:
        raise ValueError('Passed/failed quality decisions require real evidence files')
    if status == 'blocked' and not note:
        raise ValueError('Blocked gate requires a concrete reason')
    if status == 'unrun' and artifacts:
        raise ValueError('Unrun gate cannot consume completed evidence')
    result = copy.deepcopy(ledger)
    for identity in gate_ids:
        target = result['userAccepted'] if identity == 'userAccepted' else result['gates'][identity]
        for field in ('staleEvidence', 'evidenceIssue', 'invalidationReason', 'reusedFromRevision'):
            target.pop(field, None)
        target.update(status=status, evidence=copy.deepcopy(artifacts), revision=revision, note=note)
    return result


def invalidate(ledger, changed_ids, *, reason, revision=None):
    """Return new state with existing transitive dependents reset to unrun.

    Item IDs identify a source model, action, direction, or explicit edge.
    One action invalidates its own gates and related transitions. A model
    invalidates its outfit's dependent actions/directions/edges. Unrelated
    outfits and gates remain untouched. Old evidence remains in history.
    """
    changed = set(changed_ids)
    if not changed or not changed <= ledger['items'].keys() or not reason:
        raise ValueError('Existing changed item IDs and an invalidation reason required')
    affected = set(changed)
    while True:
        expanded = {identity for identity, item in ledger['items'].items()
                    if any(dependency in affected for dependency in item['dependencies'])}
        if expanded <= affected:
            break
        affected |= expanded
    result = copy.deepcopy(ledger)
    if revision is not None:
        if not isinstance(revision, str) or not revision:
            raise ValueError('Nonempty new revision required')
        result['revision'] = revision
    for identity, gate in result['gates'].items():
        if gate['item'] in affected:
            previous = {key: copy.deepcopy(value) for key, value in gate.items() if key != 'history'}
            gate.setdefault('history', []).append(previous)
            gate.pop('staleEvidence', None)
            gate.pop('evidenceIssue', None)
            gate.update(status='unrun', evidence=[], invalidationReason=reason)
        elif revision is not None and gate['status'] != 'unrun':
            gate['reusedFromRevision'] = ledger['revision']
    acceptance = result['userAccepted']
    previous = {key: copy.deepcopy(value) for key, value in acceptance.items() if key != 'history'}
    acceptance.setdefault('history', []).append(previous)
    acceptance.pop('staleEvidence', None)
    acceptance.pop('evidenceIssue', None)
    acceptance.update(status='unrun', evidence=[], invalidationReason=reason)
    return result


def summarize(ledger):
    """Report coverage and the current status of the underlying evidence."""
    ledger = refresh_evidence(ledger)
    groups = {}
    for category in ('models', 'actions', 'directions', 'transitions', 'assemblies'):
        ids = {identity for identity, item in ledger['items'].items()
               if item['category'] == category}
        counts = {gate: {state: 0 for state in STATES} for gate in GATES}
        for value in ledger['gates'].values():
            if value['item'] in ids:
                counts[value['gate']][value['status']] += 1
        groups[category] = dict(total=len(ids), gates=counts)
    audit = audit_coverage(ledger)
    unavailable_actions = ledger.get('unavailableRequiredActions', [])
    unavailable_transitions = audit['unavailableRequiredTransitions']
    coverage_ready = audit['complete'] and not unavailable_actions and not unavailable_transitions
    evidence_issues = {identity: dict(reason=record.get('evidenceIssue', record.get('note', 'Consumed evidence is stale')),
                                      paths=record.get('staleEvidence', []))
                       for identity, record in (*ledger['gates'].items(), ('userAccepted', ledger['userAccepted']))
                       if record['status'] == 'blocked' and ('evidenceIssue' in record or record.get('staleEvidence'))}
    return dict(revision=ledger['revision'], coverage=groups,
                userAccepted=ledger['userAccepted']['status'],
                requiredCapabilities=ledger.get('requiredCapabilities'),
                executableCapabilities=ledger.get('executableCapabilities'),
                unavailableRequiredActions=unavailable_actions,
                unavailableRequiredTransitions=unavailable_transitions,
                coverageComplete=audit['complete'], missingCoverage=audit['missingItems'],
                missingGates=audit['missingGates'], evidenceIssues=evidence_issues,
                preInstallGatesPassed=coverage_ready and all(value['status'] == 'passed'
                    for value in ledger['gates'].values() if value['gate'] != 'installed'),
                allRequiredGatesPassed=coverage_ready and all(value['status'] == 'passed'
                    for value in ledger['gates'].values()))


def audit_coverage(ledger, capabilities=None):
    """Check coverage rows and compare explicitly declared transition capabilities.

    ``capabilities`` optionally maps outfit IDs to {actions, reachableEdges};
    edges use the controller's {fromAction,toAction} vocabulary. Use stored
    requirements when no argument is supplied. Outfits without a stored contract
    require the default and recorded actions, 16 directions, and controller edges.
    Without an explicit executable inventory, those edges are checked for row
    and gate coverage only.
    """
    expected = {}
    executable = ledger.get('executableCapabilities')
    unavailable_transitions = []
    if capabilities is None:
        capabilities = ledger.get('requiredCapabilities') or {}
        outfits = sorted({item['outfit'] for item in ledger['items'].values()
                          if item['category'] == 'models' and item['outfit'] not in capabilities})
        actions = {outfit: dict.fromkeys(DEFAULT_ACTION_IDS) for outfit in outfits}
        for item in ledger['items'].values():
            if item['category'] == 'actions' and item['outfit'] in actions:
                actions[item['outfit']][item['action']] = None
        if outfits:
            expected = create_ledger(outfits, revision=ledger['revision'], actions=actions)['items']
    for outfit, capability in capabilities.items():
        edges = [{'outfit': outfit, 'from': edge['fromAction'], 'to': edge['toAction']}
                 for edge in capability['reachableEdges']]
        required = create_ledger([outfit], revision=ledger['revision'],
                                 actions=capability['actions'], reachable_edges=edges)
        expected.update(required['items'])
        if executable is not None:
            executable_edges = {(edge['fromAction'], edge['toAction'])
                                for edge in executable.get(outfit, {}).get('reachableEdges', ())}
            unavailable_transitions.extend(
                dict(item=identity, outfit=outfit, fromAction=item['source'], toAction=item['target'])
                for identity, item in required['items'].items()
                if item['category'] == 'transitions'
                and (item['source'], item['target']) not in executable_edges)
    missing_items = sorted(set(expected)-ledger['items'].keys())
    missing_gates = sorted(f'{identity}/{gate}' for identity in expected.keys() | ledger['items'].keys() for gate in GATES
                           if f'{identity}/{gate}' not in ledger['gates'])
    return dict(complete=bool(expected) and not missing_items and not missing_gates,
                expectedItems=expected, missingItems=missing_items, missingGates=missing_gates,
                unavailableRequiredTransitions=unavailable_transitions)


def complete_coverage(ledger, capabilities=None):
    """Return missing declared items/gates as unrun, preserving existing facts.

    This repairs a coverage omission, not an animation. The caller explicitly
    persists the returned candidate ledger; no project files are written here.
    """
    result = copy.deepcopy(ledger)
    audit = audit_coverage(result, capabilities)
    for identity in audit['missingItems']:
        result['items'][identity] = copy.deepcopy(audit['expectedItems'][identity])
    for identity in audit['missingGates']:
        item, gate = identity.rsplit('/', 1)
        result['gates'][identity] = dict(item=item, gate=gate, status='unrun', evidence=[])
    return result


def installation_readiness(ledger, capabilities=None):
    """Evaluate pre-install gates after rehashing evidence; installed is output.

    User acceptance remains a separate decision. Missing coverage and unavailable
    required actions or transitions block installation even when recorded gates pass.
    """
    current = refresh_evidence(ledger)
    audit = audit_coverage(current, capabilities)
    pending = [identity for identity, gate in current['gates'].items()
               if gate['gate'] != 'installed' and gate['status'] != 'passed']
    unavailable_actions = current.get('unavailableRequiredActions', [])
    unavailable_transitions = audit['unavailableRequiredTransitions']
    return dict(installationReady=audit['complete'] and not pending
                and not unavailable_actions and not unavailable_transitions,
                missingItems=audit['missingItems'], missingGates=audit['missingGates'],
                unavailableRequiredActions=unavailable_actions,
                unavailableRequiredTransitions=unavailable_transitions,
                pendingGates=pending, userAccepted=current['userAccepted']['status'])


def apply_capabilities(ledger, *, required, executable, unavailable_reasons=None):
    """Separate requested coverage from motions actually available at runtime.

    Both mappings use outfit -> {actions:[IDs], reachableEdges:[controller edges]}.
    Required actions remain in denominators even when their models/motions are
    absent. Missing action gates become blocked with an explicit reason; this
    function never claims that existing executable motions passed visual gates.
    Callers derive executable actions from actual frozen motion/scene files.
    """
    result = complete_coverage(ledger, required)
    result['requiredCapabilities'] = copy.deepcopy(required)
    result['executableCapabilities'] = copy.deepcopy(executable)
    unavailable = []
    for outfit, capability in required.items():
        actual = executable.get(outfit, {}).get('actions', [])
        if (not isinstance(actual, list) or any(not isinstance(value, str) or not value for value in actual)
                or len(set(actual)) != len(actual)):
            raise ValueError('Executable actions must be unique nonempty action IDs')
        for action in capability['actions']:
            identity = f'action:{outfit}:{action}'
            available = action in actual
            result['items'][identity]['executionAvailable'] = available
            if available:
                for gate in GATES:
                    record = result['gates'][identity+'/'+gate]
                    if record.pop('capabilityUnavailable', False):
                        previous = {key:copy.deepcopy(value) for key,value in record.items() if key != 'history'}
                        record.setdefault('history', []).append(previous)
                        record.update(status='unrun', evidence=[], note='Executable action is now available; checks must run')
                continue
            reason = (unavailable_reasons or {}).get(identity)
            if not isinstance(reason, str) or not reason:
                reason = 'Required action has no executable motion in the frozen runtime'
            unavailable.append(dict(item=identity, outfit=outfit, action=action, reason=reason))
            for gate in GATES:
                record = result['gates'][identity+'/'+gate]
                if record['status'] != 'unrun':
                    previous = {key:copy.deepcopy(value) for key,value in record.items() if key != 'history'}
                    record.setdefault('history', []).append(previous)
                record.update(status='blocked', evidence=[], note=reason, capabilityUnavailable=True)
    result['unavailableRequiredActions'] = unavailable
    return result


def refresh_evidence(ledger):
    """Rehash consumed evidence and block records whose files changed/disappeared.

    Run when resuming or consuming a persisted ledger. Keep the original hash
    and artifact location so a later inspection can explain the lost evidence.
    This verifies artifact identity, not the judgment expressed by that file.
    """
    result = copy.deepcopy(ledger)
    records = list(result['gates'].values())+[result['userAccepted']]
    digests = {}
    for record in records:
        if record['status'] not in ('passed', 'failed'):
            continue
        if record['status'] == 'passed' and record.get('capabilityUnavailable'):
            record.update(status='blocked', note='Required action has no executable motion in the frozen runtime')
            continue
        artifacts = record.get('evidence', ())
        if not artifacts:
            issue = 'Recorded quality decision has no evidence files'
            record.update(status='blocked', note=issue, evidenceIssue=issue)
            continue
        stale = []
        for artifact in artifacts:
            path = artifact['path']
            if path not in digests:
                try:
                    digests[path] = sha256(path)
                except OSError:
                    digests[path] = None
            if digests[path] is None or digests[path] != artifact['sha256']:
                stale.append(path)
        if stale:
            issue = 'Consumed evidence changed, disappeared, or could not be read'
            record.update(status='blocked', note=issue, evidenceIssue=issue, staleEvidence=stale)
    return result
