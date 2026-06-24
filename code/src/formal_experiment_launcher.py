#!/usr/bin/env python3
from __future__ import annotations

import argparse, json, os, subprocess, sys, time
from pathlib import Path
from typing import Any

from train_utils import enforce_single_gpu0, load_json, sha256_file, write_json

ROOT = Path(__file__).resolve().parents[1]
PLAN_PATH = ROOT/'configs/formal_experiment_plan.json'
MANIFEST_PATH = ROOT/'outputs/formal/formal_experiment_manifest.json'

FINGERPRINT_FILES = [
 'configs/data_protocol.json','configs/experiment_protocol.json','configs/formal_experiment_plan.json',
 'configs/lstm_h90.json','configs/lstm_h365.json','configs/transformer_h90.json','configs/transformer_h365.json','configs/proposed_h90.json','configs/proposed_h365.json',
 'data/processed/window_dataset_metadata.json','data/processed/modeling_preprocessor_train_fit.json',
 'data/processed/windows_h90_train.npz','data/processed/windows_h90_val.npz','data/processed/windows_h90_test.npz',
 'data/processed/windows_h365_train.npz','data/processed/windows_h365_val.npz','data/processed/windows_h365_test.npz',
 'src/models/lstm_direct.py','src/models/transformer_direct.py','src/models/decomp_tcn_transformer.py',
 'src/train_lstm.py','src/train_transformer.py','src/train_proposed.py','src/evaluate_forecast.py','src/masked_metrics.py','src/forecast_dataset.py','src/train_utils.py'
]

def parse_args():
    p=argparse.ArgumentParser()
    p.add_argument('--phase', choices=['plan','train-val'], required=True)
    p.add_argument('--dry-run', action='store_true')
    p.add_argument('--confirm-formal-train', action='store_true')
    return p.parse_args()

def load_plan(): return load_json(PLAN_PATH)

def validate_plan(plan: dict[str,Any]) -> None:
    runs=plan['runs']
    if len(runs)!=30 or len({r['run_id'] for r in runs})!=30: raise ValueError('formal plan must contain 30 unique runs')
    combos={(r['model_type'],r['horizon'],r['seed']) for r in runs}
    expected={(m,h,s) for m in plan['models'] for h in plan['horizons'] for s in plan['formal_seeds']}
    if combos != expected: raise ValueError('formal plan coverage mismatch')
    for r in runs:
        if 'test' in r['command'].lower(): raise ValueError(f"train command contains test: {r['run_id']}")

def create_manifest(plan):
    files={rel:{'sha256':sha256_file(ROOT/rel)} for rel in FINGERPRINT_FILES}
    payload={'created_time_unix':time.time(),'plan_sha256':sha256_file(PLAN_PATH),'file_count':len(files),'files':files,'plan_summary':{'total_runs':plan['total_runs'],'models':plan['models'],'horizons':plan['horizons'],'seeds':plan['formal_seeds']}}
    write_json(MANIFEST_PATH,payload)
    return payload

def load_manifest():
    if not MANIFEST_PATH.exists(): raise FileNotFoundError(f'missing manifest: {MANIFEST_PATH}')
    return load_json(MANIFEST_PATH)

def check_manifest():
    manifest=load_manifest(); drift=[]
    for rel,info in manifest['files'].items():
        cur=sha256_file(ROOT/rel)
        if cur != info['sha256']: drift.append({'path':rel,'expected':info['sha256'],'actual':cur})
    if drift: raise RuntimeError('fingerprint drift: '+json.dumps(drift,ensure_ascii=False))
    return manifest

def command_for_run(r):
    return ['python', r['training_script'], '--config', r['config_file'], '--output-dir', r['output_dir'], '--seed', str(r['seed'])]

def validate_completed_run(r):
    out=ROOT/r['output_dir']; required=['best_checkpoint.pt','last_checkpoint.pt','summary.json','train_log.csv','run_metadata.json']
    missing=[x for x in required if not (out/x).exists()]
    if missing: raise RuntimeError(f"{r['run_id']} missing {missing}")
    summary=load_json(out/'summary.json'); meta=load_json(out/'run_metadata.json')
    if summary.get('test_evaluated') is not False or meta.get('test_data_loaded') is not False: raise RuntimeError('test isolation failed')
    if summary.get('horizon') != r['horizon'] or summary.get('seed') != r['seed'] or summary.get('model_type','lstm_direct') != r['model_type']: raise RuntimeError('summary mismatch')
    if r['model_type']=='lstm_direct' and 'model_type' not in summary: pass
    if r['model_type']=='lstm_direct': pass
    if meta.get('CUDA_VISIBLE_DEVICES') not in (None,'0') and meta.get('CUDA_VISIBLE_DEVICES')!='0': raise RuntimeError('bad CUDA_VISIBLE_DEVICES')
    for k in ['best_val_masked_mse_raw','best_val_masked_mae_raw']:
        v=summary.get(k); 
        if not isinstance(v,(int,float)) or not (v==v) or abs(v)==float('inf'): raise RuntimeError(f'bad metric {k}')
    write_json(out/'run_status.json', {'run_id':r['run_id'],'status':'completed','validated_time_unix':time.time(),'manifest_sha256':sha256_file(MANIFEST_PATH)})

def run_train_val(plan, dry_run, confirm):
    validate_plan(plan); enforce_single_gpu0(); check_manifest()
    if dry_run:
        for r in plan['runs']: print('CUDA_VISIBLE_DEVICES=0 '+' '.join(command_for_run(r)))
        return
    if not confirm: raise SystemExit('Refusing formal training without --confirm-formal-train')
    env=os.environ.copy(); env['CUDA_VISIBLE_DEVICES']='0'
    for r in plan['runs']:
        out=ROOT/r['output_dir']; out.mkdir(parents=True,exist_ok=True)
        status_path=out/'run_status.json'
        if status_path.exists():
            st=load_json(status_path)
            if st.get('status')=='completed':
                validate_completed_run(r); print('skip completed', r['run_id']); continue
        write_json(status_path, {'run_id':r['run_id'],'status':'running','start_time_unix':time.time(),'manifest_sha256':sha256_file(MANIFEST_PATH)})
        with (out/'stdout.log').open('w') as so, (out/'stderr.log').open('w') as se:
            res=subprocess.run(command_for_run(r), cwd=ROOT, env=env, stdout=so, stderr=se)
        if res.returncode != 0:
            write_json(status_path, {'run_id':r['run_id'],'status':'failed','returncode':res.returncode,'end_time_unix':time.time()}); raise RuntimeError(f"run failed {r['run_id']}")
        validate_completed_run(r)

def main():
    args=parse_args(); plan=load_plan(); validate_plan(plan)
    if args.phase=='plan':
        m=create_manifest(plan); print(f"wrote {MANIFEST_PATH} file_count={m['file_count']} runs={len(plan['runs'])}")
    elif args.phase=='train-val':
        run_train_val(plan,args.dry_run,args.confirm_formal_train)
if __name__=='__main__': main()
