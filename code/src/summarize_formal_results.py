#!/usr/bin/env python3
from __future__ import annotations
import argparse, csv, json, math
from pathlib import Path
from statistics import mean, stdev
from collections import defaultdict

ROOT = Path(__file__).resolve().parents[1]
MODELS=['lstm_direct','transformer_direct','decomp_tcn_transformer_direct']
HORIZONS=[90,365]
SEEDS=[2026,2027,2028,2029,2030]

def parse_args():
    p=argparse.ArgumentParser(); p.add_argument('--input-root',default='outputs/formal'); p.add_argument('--output-dir',default='outputs/formal/summary'); return p.parse_args()

def load_json(p):
    with Path(p).open(encoding='utf-8') as f: return json.load(f)

def finite(x): return isinstance(x,(int,float)) and math.isfinite(float(x))

def collect(input_root: Path):
    rows=[]
    for model in MODELS:
        for h in HORIZONS:
            seen=set()
            for seed in SEEDS:
                test_dir=input_root/'test'/model/f'h{h}'/f'seed{seed}'
                metrics_path=test_dir/'test_metrics.json'
                if not metrics_path.exists(): raise RuntimeError(f'missing {metrics_path}')
                metrics=load_json(metrics_path)
                train_summary=load_json(input_root/'train_val'/model/f'h{h}'/f'seed{seed}'/'summary.json')
                meta=load_json(test_dir/'test_evaluation_metadata.json')
                if seed in seen: raise RuntimeError(f'duplicate seed {model} h{h} {seed}')
                seen.add(seed)
                if metrics.get('manifest_sha256') != meta.get('manifest_sha256'): raise RuntimeError('manifest mismatch')
                for k in ['test_masked_mse_raw','test_masked_mae_raw']:
                    if not finite(metrics.get(k)): raise RuntimeError(f'nonfinite {k}')
                rows.append({
                    'model_type':model,'horizon':h,'seed':seed,'best_epoch':train_summary['best_epoch'],'parameter_count':train_summary['parameter_count'],
                    'best_val_masked_mse_raw':train_summary['best_val_masked_mse_raw'],'best_val_masked_mae_raw':train_summary['best_val_masked_mae_raw'],
                    'test_masked_mse_raw':metrics['test_masked_mse_raw'],'test_masked_mae_raw':metrics['test_masked_mae_raw'],
                    'test_observed_count':metrics['test_observed_count'],'test_observed_ratio':metrics['test_observed_ratio'],
                    'training_duration_seconds':train_summary.get('training_duration_seconds',train_summary.get('training_seconds')),
                    'actual_device':meta.get('actual_device'),'gpu_name':meta.get('gpu_name'),'manifest_sha256':meta.get('manifest_sha256'),'checkpoint_sha256':meta.get('checkpoint_sha256')
                })
            if len(seen)!=5: raise RuntimeError(f'need 5 seeds for {model} h{h}')
    if len(rows)!=30: raise RuntimeError('expected 30 test results')
    return rows

def summarize(rows):
    groups=defaultdict(list)
    for r in rows: groups[(r['model_type'],r['horizon'])].append(r)
    out=[]
    for (model,h),rs in sorted(groups.items()):
        if len(rs)!=5: raise RuntimeError('group does not have 5 runs')
        seeds=sorted(r['seed'] for r in rs)
        if len(set(seeds))!=5: raise RuntimeError('duplicate seeds')
        out.append({'model_type':model,'horizon':h,'n_runs':5,'seeds':' '.join(map(str,seeds)),
            'test_mse_mean':mean(float(r['test_masked_mse_raw']) for r in rs),'test_mse_sample_std':stdev(float(r['test_masked_mse_raw']) for r in rs),
            'test_mae_mean':mean(float(r['test_masked_mae_raw']) for r in rs),'test_mae_sample_std':stdev(float(r['test_masked_mae_raw']) for r in rs),
            'val_mae_mean':mean(float(r['best_val_masked_mae_raw']) for r in rs),'val_mae_sample_std':stdev(float(r['best_val_masked_mae_raw']) for r in rs),
            'best_epoch_mean':mean(float(r['best_epoch']) for r in rs),'parameter_count':rs[0]['parameter_count']})
    return out

def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f, fieldnames=list(rows[0].keys()), lineterminator='\n'); w.writeheader(); w.writerows(rows)

def main():
    args=parse_args(); input_root=ROOT/args.input_root; outdir=ROOT/args.output_dir
    rows=collect(input_root); summary=summarize(rows)
    write_csv(outdir/'per_run_results.csv', rows); write_csv(outdir/'summary_by_model_horizon.csv', summary)
    audit=outdir/'formal_results_audit.md'
    audit.write_text('# 正式实验结果审计\n\n30 次运行完整；每组 5 个种子；统计使用样本标准差 ddof=1；test 结果不得用于反向调参。\n',encoding='utf-8')
    print(f'wrote {outdir}')
if __name__=='__main__': main()
