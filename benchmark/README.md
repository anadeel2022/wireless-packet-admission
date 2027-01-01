# Frozen training and flow-based reservations

Supplementary Section 9 uses a 130-slot production window. Six startup probes precede it. The first ten production slots carry alternating probes. Admission covers slots 10 through 129, followed by at most two drain slots. Each device has eight observations. For the two learning policies, CS denotes the Jeffreys mixture confidence sequence and MLE denotes the observed success fraction. Both estimates remain fixed during service. L-LDF and RAC use supplied probabilities and start with the same service window.

The 512-slot reference study uses earliest deadline first (EDF). The benchmark uses an integral flow assignment. They can select different packets even when both pass the same feasibility test. The weak-link tables report their outcomes separately.

## Reproduce the results

Use Python 3.12 and run these commands from the repository root in a fresh copy with assertions enabled. The first check uses the distributed snapshot. Regenerating figures changes PDF metadata.

```sh
python verify_package.py
python -m pip install -r requirements.txt
python benchmark/regenerate.py
python benchmark/check_states.py
python benchmark/check_edf.py
python benchmark/numerics.py
python benchmark/check_order.py
python benchmark/plot_benchmark.py
python benchmark/validate_tables.py
```

The first simulation command writes to benchmark/rerun/ and compares all fields against the compressed CSV files in [original](original). The plotting command reads those reference records, writes statistics to [data](data) and creates six vector [figures](../paper/figures/benchmark). For a quick consistency check, run only the final command on a fresh copy. To run the 12 unit tests, change to benchmark/benchmark_code and run `python -m unittest discover -s tests`.

| Figure | Evidence | Interpretation |
| --- | --- | --- |
| S9 | [Means](data/comparison.csv) and [paired contrasts](data/contrasts.csv) | 1,000 paired seeds per scenario. Moderate-load CS minus MLE is −23.236 packets per run. |
| S10 | [Device means](data/comparison.csv) | Device counts sum to aggregate deliveries on every run. |
| S11 | [Sensitivity](data/sweeps.csv) | 300 paired seeds per setting. Total probes include six startup probes. The admission window has 136 minus the total probe count slots. |
| S12 | [Device counts](data/scale.csv) | The plotted fraction averages per-run admission fractions. The pooled fraction is reported separately. |
| S13 | [Failures and targets](data/reliability.csv) | Each interval recomputes pooled failures divided by admissions in 2,000 whole-seed bootstrap resamples. |
| S14 | [Bound and expectation](original/block_bound_summary.csv.gz) and [conditional values](data/flow_exact.csv) | Ten 12-slot blocks bound the same 120-slot horizon as the full recursion. |

The scenario seeds run from 348101 through 349100. Sensitivity seeds run from 1348101 through 1348400 and network-size seeds from 2348101 through 2348400. Mean intervals use 1.96 standard errors. The bootstrap uses seed 850.

## Independent checks

[Reservation checks](data/checks.json) compare the prefix test with exhaustive assignments and integral max flow. The [EDF ledger](data/ledger.csv) covers 982,324 admissions in 8,000 runs. The [weak-link comparison](data/weak_summary.csv) distinguishes open and unsafe gates from observed exhaustion. A zero in the K columns of the run records denotes a closed gate. Failure fractions are undefined when no packets are admitted.

The historical recursion sorts by packet identifier. The [independent recursion](check_order.py) preserves the simulator's admission order and absolute slot identifiers. They agree within 1e-9 deliveries for all 360 conditional block values and four full expectations in this benchmark. This check concerns these settings only.
