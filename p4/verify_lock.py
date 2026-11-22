"""Verify the P4 design record and inherited code locks, without opening data."""
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    return hashlib.sha256(path.read_bytes().replace(b'\r\n', b'\n')).hexdigest()


def check_files(base, expected):
    for name, wanted in expected.items():
        path = (base / name).resolve()
        if not path.is_relative_to(base.resolve()):
            raise ValueError(f'Path outside record directory: {name}')
        if digest(path) != wanted:
            raise ValueError(f'Hash mismatch: {path}')
    return len(expected)


def verify():
    folder = ROOT / 'p4'
    lock = json.loads((folder / 'LOCK.json').read_text(encoding='utf-8'))
    checked = check_files(folder, lock['p4_files_sha256_lf'])
    inherited = lock['inherited']
    if digest(ROOT / 'p2' / 'LOCK.json') != inherited['p2_lock_sha256_lf']:
        raise ValueError('P2 lock changed')
    p2 = json.loads((ROOT / 'p2' / 'LOCK.json').read_text(encoding='utf-8'))
    checked_p2 = check_files(ROOT / 'p2', p2['p2_files_sha256_lf'])
    checked_p1 = check_files(ROOT, p2['p1_repo_files_sha256_lf'])
    checked_p3 = check_files(ROOT, inherited['p3_code_sha256_lf'])
    plan = json.loads((folder / 'plan.json').read_text(encoding='utf-8'))
    evidence = json.loads((folder / 'evidence.json').read_text(encoding='utf-8'))
    required = {'centrality', 'mmr_diversity', 'cluster', 'candidate_informed',
                'lead', 'random_mean', 'k_center', 'largest_cluster', 'rcd',
                'graphcluster', 'pgr_sentence'}
    if set(plan['selectors']) != required:
        raise ValueError('Required comparator suite is incomplete')
    if any(len(v.get('dev_grid', [])) > 6 for v in plan['selectors'].values()):
        raise ValueError('Dev configuration limit exceeded')
    if plan['outcome'] != 'A' or plan['winner'] != 'mmr:1':
        raise ValueError('P4 winner/decision changed')
    if plan['reader'] != {'encoder': 'e5', 'scorer': 'S2', 'unit': 64,
                          'm': 200, 'aggregator': 'max', 'R1': 'max',
                          'concepts': 7201}:
        raise ValueError('Primary P2 configuration changed')
    if plan['primary']['k'] != 4 or plan['primary']['population'] != 'E4':
        raise ValueError('Primary budget or population changed')
    if plan['access']['test_access_authorized'] or plan['access']['test_records_read']:
        raise ValueError('This P4 record must retain its pre-test boundary')
    if plan['readiness']['execution_manifest_complete']:
        raise ValueError('Design record must not imply implementation completion')
    if len(plan['inference']['secondary_contrasts']) != 9:
        raise ValueError('Secondary family size changed')
    comparisons = evidence['primary_paired_differences']
    primary = [x for x in comparisons if x['family'] == 'mmr'
               and x['baseline'] in ('lead', 'random_mean')]
    if len(primary) != 2 or any(float(x['ci_low']) <= 0 for x in primary):
        raise ValueError('Outcome A not supported by sealed pilot evidence')
    if evidence['audit']['status'] != 'PASS' or evidence['audit']['test_read']:
        raise ValueError('P3 audit status invalid')
    return {'status': 'PASS', 'p4_files_checked': checked,
            'p2_files_checked': checked_p2, 'p1_code_files_checked': checked_p1,
            'p3_code_files_checked': checked_p3, 'outcome': 'A',
            'winner': 'mmr:1', 'design_finalized': True,
            'execution_manifest_complete': False, 'test_access_authorized': False,
            'test_records_read_by_verifier': False,
            'scope': 'Record hashes, inherited code and design consistency; no dataset access',
            'p4_lock_sha256_lf': digest(folder / 'LOCK.json')}


if __name__ == '__main__':
    print(json.dumps(verify(), indent=2))
