"""Summarize saved final-test CSVs; never rerun inference or select a model."""
import argparse
import csv
from datetime import datetime
import json
import math
from pathlib import Path
import statistics

CODE=Path(__file__).resolve().parents[1]

def summarize(run_ids):
    settings=json.loads((CODE/'reproduction/settings.json').read_text())
    output=Path(settings['output_root'])
    config=Path(settings['configs']['fusion']).name
    train,val,test=settings['collections']
    per_run=[]
    for run in run_ids:
        for stage in ['cfp','oct','fusion','fusion_test']:
            receipt=CODE/f'reproduction/completed/{stage}_run{run}.json'
            if not receipt.is_file():raise FileNotFoundError(receipt)
        path=output/test/'Predictions'/train/val/config/f'runs_{run}'/'eval_results.csv'
        with path.open(newline='') as f:
            rows=list(csv.DictReader(f))
        metrics={row['']:float(row['mean']) for row in rows}
        expected={'sensitivity','specificity','f1','auc','ap','accuracy'}
        if set(metrics)!=expected or not all(math.isfinite(v) and 0<=v<=1 for v in metrics.values()):
            raise ValueError(f'Invalid or incomplete metric CSV: {path}')
        per_run.append({'seed':run,'metrics':metrics,'source_csv':str(path)})
    stats={}
    for name in per_run[0]['metrics']:
        values=[r['metrics'][name] for r in per_run]
        stats[name]={'mean':statistics.mean(values),'sample_std':statistics.stdev(values) if len(values)>1 else None,
                     'values':values,'mean_percent':100*statistics.mean(values),
                     'sample_std_percentage_points':100*statistics.stdev(values) if len(values)>1 else None}
    return {'created_at':datetime.now().astimezone().isoformat(),'seeds':run_ids,'n_runs':len(run_ids),
            'metric_source':'Official saved final-test eval_results.csv, rounded to 4 decimals before aggregation',
            'standard_deviation':'Sample standard deviation across independent seed runs, ddof=1; not a confidence interval',
            'protocol':'448, batch8, CFP/OCT FP32, fusion BF16, EI_USE_SDPA=1; fixed official train/val/test splits',
            'per_run':per_run,'aggregate':stats}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-ids',type=int,nargs='+',default=[0,1,2])
    p.add_argument('--output',type=Path,default=CODE/'reproduction/three_seed_results.json')
    args=p.parse_args()
    if len(set(args.run_ids))!=len(args.run_ids):p.error('Duplicate run IDs')
    report=summarize(args.run_ids)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))

if __name__=='__main__':main()
