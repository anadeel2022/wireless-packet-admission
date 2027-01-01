"""Regenerate all six source tables for the 130-slot benchmark."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import csv
import gzip
import sys

root = Path(__file__).resolve().parent
sys.path.insert(0, str(root / 'benchmark_code'))
import run_final_evaluation as lib

out = root / 'rerun'
out.mkdir(exist_ok=True)

def scenario(k):
    cases = lib.main_cases
    case = cases()[k]
    path = out / str(k)
    path.mkdir(exist_ok=True)
    try:
        lib.main_cases = lambda: [case]
        lib.run_main(348101, 1000, path)
        lib.run_block_bounds(path)
    finally:
        lib.main_cases = cases

if __name__ == '__main__':
    with ProcessPoolExecutor(6) as pool:
        jobs = [pool.submit(scenario,i) for i in range(4)]
        jobs += [pool.submit(lib.run_sensitivities,1348101,300,out),
                 pool.submit(lib.run_scale,2348101,300,out)]
        for job in jobs:
            job.result()
    combined = ['main_runs.csv','block_bound_summary.csv','block_bound_components.csv','rac_lp_solutions.csv']
    for name in combined:
        records = []
        for k in range(4):
            with open(out/str(k)/name,newline='') as stream:
                records.extend(csv.DictReader(stream))
        lib.write_csv(out/name,records)
    for name in combined + ['scale_runs.csv','sensitivity_runs.csv']:
        with open(out/name,newline='') as f,gzip.open(root/'original'/(name+'.gz'),'rt',newline='') as g:
            rows = list(csv.DictReader(f))
            archived = list(csv.DictReader(g))
        assert len(archived)==len(rows)
        print(name,len(archived),sum(x!=y for x,y in zip(archived,rows)),'differing records')
        assert rows==archived, 'Record mismatch in '+name
