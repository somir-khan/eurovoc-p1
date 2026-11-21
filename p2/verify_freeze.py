"""Verify the P2 lock and inputs without running inference or selector comparisons."""
import argparse
import hashlib
import json
from pathlib import Path


def digest(path, canonical_text=False):
    data = path.read_bytes()
    if canonical_text:
        data = data.replace(b'\r\n', b'\n')
    return hashlib.sha256(data).hexdigest()


def verify(results_root=None):
    folder = Path(__file__).resolve().parent
    repo = folder.parent
    lock = json.loads((folder / 'LOCK.json').read_text(encoding='utf-8'))
    for name, expected in lock['p2_files_sha256_lf'].items():
        actual = digest(folder / name, canonical_text=True)
        if actual != expected:
            raise ValueError('P2 frozen file changed: ' + name)
    for name, expected in lock['p1_repo_files_sha256_lf'].items():
        if digest(repo / name, canonical_text=True) != expected:
            raise ValueError('P1 dependency changed: ' + name)
    bundle = json.loads((folder / 'input_manifest.json').read_text(encoding='utf-8'))
    for name, expected in bundle['input_hashes'].items():
        if digest(repo / 'inputs' / name) != expected:
            raise ValueError('Input changed: ' + name)
    if digest(repo / 'inputs/manifest.json') != lock['input_bundle_manifest_sha256_raw']:
        raise ValueError('Original input bundle manifest changed')
    freeze = json.loads((folder / 'freeze.json').read_text(encoding='utf-8'))
    populations = json.loads((folder / 'populations.json').read_text(encoding='utf-8'))
    concepts = [json.loads(line)['concept_id'] for line in
                (repo / 'inputs/concept_reader_text_en.jsonl').read_text(encoding='utf-8').splitlines()]
    if len(concepts) != 7201 or len(set(concepts)) != 7201:
        raise ValueError('Full 7201-concept universe is not intact')
    if freeze['vocabulary']['train_seen_filter'] or freeze['vocabulary']['size'] != 7201:
        raise ValueError('Vocabulary policy changed')
    if any(len(ids) != 982 or len(set(ids)) != 982 for ids in populations.values()):
        raise ValueError('Invalid frozen development populations')
    if not all(set(ids) == set(populations['E4']) for ids in populations.values()):
        raise ValueError('Budget populations differ from frozen common population')
    checked = 0
    if results_root is not None:
        artifacts = json.loads((folder / 'p1_artifact_manifest.json').read_text(encoding='utf-8'))
        root = Path(results_root)
        for name, expected in artifacts['sha256_raw'].items():
            if digest(root / name) != expected:
                raise ValueError('P1 cached artifact changed: ' + name)
            checked += 1
    return {'status': 'PASS', 'lock_sha256_lf': digest(folder/'LOCK.json', True),
            'freeze_sha256_lf': digest(folder/'freeze.json', True),
            'p2_files_checked': len(lock['p2_files_sha256_lf']),
            'p1_dependencies_checked': len(lock['p1_repo_files_sha256_lf']),
            'input_files_checked': len(bundle['input_hashes']) + 1,
            'cached_artifacts_checked': checked, 'test_read': False, 'P3_executed': False}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results-root', type=Path,
                        help='P1 results directory containing e5/, bge/, mpnet/ and summary/')
    args = parser.parse_args()
    print(json.dumps(verify(args.results_root), indent=2))
