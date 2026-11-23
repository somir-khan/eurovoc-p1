"""Verify the execution freeze without reading a dataset archive."""
import importlib.metadata
import json
import os
import sys
from pathlib import Path
from p1lib import ROOT,read,sha
from p2.verify_freeze import digest
from p4.verify_lock import verify as verify_p4
from confirmatory.io import PACKAGES,verify_outputs


def verify(dev_root=None,runtime=False):
    verify_p4();lock=read(ROOT/'execution/LOCK.json')
    for name,wanted in lock['files_sha256_lf'].items():
        p=(ROOT/name).resolve()
        if not p.is_relative_to(ROOT.resolve()) or digest(p,True)!=wanted:raise RuntimeError('Execution file changed: '+name)
    manifest=read(ROOT/'execution/manifest.json')
    for name,wanted in manifest['assets_sha256_raw'].items():
        if sha(ROOT/name)!=wanted:raise RuntimeError('Frozen asset changed: '+name)
    if manifest['test_access_authorized'] or manifest['test_read']:raise RuntimeError('Freeze must remain pre-test')
    evidence=read(ROOT/'execution/evidence/dev_selection.json')
    if evidence['chosen']!=manifest['chosen'] or evidence['best_label_blind_control']!='rcd':
        raise RuntimeError('Frozen dev choices differ')
    checked=0
    if dev_root is not None:
        for sub,name in [('', 'calibration_complete.json'),('timing','timing_complete.json')]:
            expected=read(ROOT/'execution/evidence'/name);base=Path(dev_root)/sub
            if read(base/'COMPLETE.json')!=expected:raise RuntimeError('Wrong dev completion record')
            verify_outputs(base,expected);checked+=len(expected['output_sha256_raw'])
    if runtime:
        if sys.version_info[:2] not in ((3,11),(3,12)):raise RuntimeError('Use Python 3.11 or 3.12')
        packages=manifest['runtime_packages']
        for name,wanted in packages.items():
            if importlib.metadata.version(name)!=wanted:raise RuntimeError('Runtime dependency differs: '+name)
        from prepare_confirmatory import model_hashes
        if model_hashes()!=read(ROOT/'inputs/confirmatory/manifest.json')['language_model_sha256_raw']:
            raise RuntimeError('spaCy model changed')
        from huggingface_hub import hf_hub_download
        for key,spec in manifest['model_files'].items():
            for name,wanted in spec['sha256_raw'].items():
                p=Path(hf_hub_download(spec['repo'],name,revision=spec['revision'],local_files_only=True))
                if sha(p)!=wanted:raise RuntimeError('Model runtime file changed: '+key+'/'+name)
    return dict(status='PASS',execution_lock_sha256_lf=digest(ROOT/'execution/LOCK.json',True),
                execution_package_locked=True,new_execution_gpu_smoke_required=True,
                files_checked=len(lock['files_sha256_lf']),assets_checked=len(manifest['assets_sha256_raw']),
                dev_outputs_checked=checked,runtime_checked=runtime,test_read=False,test_access_authorized=False)


def check_authorization(path,lock_hash):
    if path is None:raise PermissionError('Test access is disabled. A separate explicit user authorization record is required.')
    a=read(Path(path))
    if (a.get('status')!='USER_AUTHORIZED_TEST_EXECUTION' or a.get('execution_lock_sha256_lf')!=lock_hash
        or a.get('scope')!='one_official_test_prediction_and_evaluation' or not a.get('user_instruction','').strip()
        or not a.get('dev_smoke_sha256_raw')):
        raise PermissionError('Missing or incompatible explicit test authorization')
    smoke=read(Path(a['dev_smoke_path']))
    if (sha(Path(a['dev_smoke_path']))!=a['dev_smoke_sha256_raw'] or smoke.get('status')!='EXECUTION_DEV_SMOKE_PASS'
        or smoke.get('execution_lock_sha256_lf')!=lock_hash or smoke.get('test_read') is not False):
        raise PermissionError('Authorization does not reference an intact passing dev smoke')
    return a


def protect_output(output,dev_root,archive=None):
    p=Path(output).resolve()
    # All execution outputs must be new dedicated descendants of results/execution.
    base=(ROOT/'results/execution').resolve()
    if p==base or not p.is_relative_to(base):raise ValueError('Use a named directory below results/execution')
    d=Path(dev_root).resolve()
    if p==d or p.is_relative_to(d) or d.is_relative_to(p):raise ValueError('Output overlaps dev evidence')
    if archive and Path(archive).resolve().is_relative_to(p):raise ValueError('Output contains its own source archive')
