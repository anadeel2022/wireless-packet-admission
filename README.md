# Training Allocation and Timely Service for Reliability-Constrained Wireless Packet Admission

Adeel Iqbal, Heejung Yu and Sung Won Kim

This repository accompanies the manuscript on allocating radio time between link training and deadline-constrained service. It contains the finite-state solver, packet simulations, industrial trace aggregates, mobility study, run-level results and plotting scripts.

## Reproducing the supplementary benchmark

The [130-slot benchmark](benchmark/README.md) includes the four-policy comparison, sensitivity sweeps, per-device reliability audit and exact block calculations in supplementary Section 9. Its [six figures](paper/figures/benchmark) use a separate folder because the 512-slot reference experiment uses EDF and different training budgets. The [packet ledger](benchmark/data/ledger.csv) and [weak-link results](benchmark/data/weak_summary.csv) report reservation checks and observed packet failures separately.

After installing the dependencies, run `python benchmark/validate_tables.py` from the repository root to check the saved results. To regenerate the 19 statistical figures from the distributed data, run the following commands in a working copy.

```sh
python reproduce.py figures
python mobility/figure.py
python scalability/plot.py
python benchmark/plot_benchmark.py
```

## Scalability and reservation audit

The [scalability extension](scalability/README.md) includes [78 exact service comparisons](scalability/exact_results.csv), [joint allocation searches](scalability/joint_checked.csv), [large-network simulations](scalability/scale_results.csv), [the packet audit](scalability/audit.csv) and [the figure](scalability/Scalability.pdf). Follow its separate Linux or WSL workflow. The largest exact service, joint allocation and simulated networks have six, four and 256 devices, respectively.

## Verify the supplied results

Download the repository as a ZIP and extract it, or clone it. From the repository root, run `python verify_package.py` before regenerating files. This uses only the Python standard library. Run experiments in a separate copy because they overwrite output files.

## Where to start

| Question | Implementation | Evidence |
|---|---|---|
| How many probes does each device need? | [Design](code/design.py) and [independent audit](code/independent_audit.py) | [Optimized frontier](data/audit_frontier.csv) |
| How does allocation affect timely delivery? | [Allocation](code/allocation.py) and [baseline definitions](COMPARISONS.md) | [Paired profile results](data/profile_summary.csv) |
| How do consecutive losses affect retries? | [Industrial replay](code/replay_blocks.py) | [Radio observations](data/field_inputs.csv) |
| How does contact duration affect retraining? | [Mobile collector](mobility/passby.py) | [Paired differences](mobility/paired.csv) and [figure](mobility/Mobility_Contact.pdf) |

The fixed-site radio replay and the synthetic mobile route are separate experiments. The mobile study uses 1,000 paired contacts per configuration. The 66,000 policy evaluations include repeated use of the same arrival and outcome arrays.

## Running the experiments

The command `reproduce.py all` runs the main experiments. Run the two mobility commands separately as shown below.

Python 3.12 was used for the reported results. The dependency versions are pinned in requirements.txt. All simulations run on a CPU. Default reproduction uses the included block aggregates offline. The mobility simulation uses up to seven worker processes. Use a normal interpreter with assertions enabled.

In Windows PowerShell, open the extracted folder and run

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe reproduce.py all
```

On Linux or macOS with a compatible Python environment, run

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python reproduce.py all
```

Use `python reproduce.py comparisons` to regenerate the external comparisons and persistence study from the bundled core results. For full source details, see [COMPARISONS.md](COMPARISONS.md). You can also run only the figure script or only the checks. With the virtual environment active, use `python reproduce.py figures` or `python reproduce.py validate`. Run `python reproduce.py --help` for all individual stages. Output goes to data/ and paper/figures/. Repeating a stage replaces the corresponding outputs in that copy. Keep the original ZIP for baseline times. Timings, system metadata, PDF metadata and compression headers can change on reruns.

## Study design and implementation

The paper's device indices start at one. The device column is zero-based in the per-link training files. The dispatch_devices file uses one-based numbering. Suffixes 1 and 2 in control_runs and network comparisons follow the paper. In the archival replay, suffixes 0 and 1 are zero-based. A zero retry floor in any file denotes a closed gate. A closed gate has no conditional retry risk. Missing conditional fractions are undefined, not zero. The input probability vectors are for simulation and exact scoring. CP and CS decisions depend on the observed count and prespecified parameters. The known-link control uses the true success probability. Controlled planning uses the reference profile even when evaluation uses a different one.

The paper's CP rule is the one-sided Clopper–Pearson construction. CS inverts a Jeffreys beta-mixture confidence sequence. MLE is the plug-in estimate. True is the known-link control. In the channel-drop data, True freezes the initial link probability and therefore represents a stale control after the change. All EDF methods share the same service window. Service is credited to the admission cohort until the drain ends. Exactly one radio attempt can occupy a slot. The additional drift margins use the same potential outcomes as the drop case.

The subdirectory archive/ contains the subset of the supplied simulator needed for historical replay, its original manifest and archived aggregates. The upstream version string is in archive/evidence_iot/__init__.py. The newer study is identified by the package manifest and content hashes. Early contextual L-LDF and RAC rows in archive/main_runs.csv are preserved for provenance and excluded from the new numerical claims. Their associated source is unnecessary to reproduce the comparisons in this study. The historical replay checks the two frozen policies only. The old 2 to 6 device aggregation is included for provenance.

## Output map

| Manuscript evidence | Programs in code/ | Files in data/ |
|---|---|---|
| Archival checks | replay.py, old_flow.py | replay.csv.gz, replay_summary.csv, old_flow.csv, old_scale.csv |
| Joint design and frontier | design.py, policy.py, decompose.py | design_frontier.csv, access.csv, planned.csv, control_runs.csv.gz, control_summary.csv, control_pairs.csv, conditional_service.csv, control_decomposition.csv |
| Fixed allocations with the same optimal controller | quotas.py | quotas.csv, quotas_fixed.csv |
| Matched statistical gates and exhaustion | experiment.py | designs.csv, runs/, aggregate.csv, by_device.csv, paired.csv |
| Gate distribution and sensitivity | model.py, analysis.py | gate_laws.csv, plateau.csv, sample_grid.csv, target.csv |
| Information and training lengths | analysis.py, dynamic.py | information.csv, training.csv, best_greedy.csv, best_envelope.csv |
| Block bounds and service recursion | dynamic.py, analysis.py, decompose.py | blocks.csv, robust.csv, exact_greedy.csv, edf_check.csv |
| Equal-cost and equal-access training | network.py | network.csv, network_devices.csv, network_pairs.csv, network_runs.csv.gz |
| Adaptive and fixed quotas | allocation.py | allocation_summary.csv, allocation_pairs.csv, allocation_devices.csv, allocation_runs.csv.gz |
| Native threshold classification | classification.py | classification.csv, classification_runs.csv.gz |
| Random design profiles | allocation.py, profiles.py | profile_cases.csv.gz, profile_summary.csv, random_runs.csv.gz, random_pairs.csv, random_service.csv |
| Service priorities | dispatch.py | dispatch_cases.csv, dispatch_summary.csv, dispatch_pairs.csv, dispatch_devices.csv, dispatch_runs.csv.gz |
| Independent comparator checks | benchmark_checks.py | benchmark_checks.json, lldf_check.csv, lldf_check_runs.csv |
| Device scaling | experiment.py | fixed, constant and stress scenarios in runs/ and aggregate.csv |
| Decision time, feasibility and threshold checks | verify.py, numerics.py | timing.csv, platform.json, checks.json, numerical_check.json, decimal_cutoffs.csv.gz |
| Abrupt link changes | drift.py | drift.csv, drift_runs.csv.gz |
| State persistence | persistence.py | persistence.csv, persistence_runs.csv.gz |
| Vector figures | plot.py | Reads the listed CSVs and writes paper/figures/*.pdf |

The numerical tables in the manuscript are typeset from these data. The LaTeX project is independent of the Python environment. Replacing a plot in the manuscript requires copying the generated PDF with its existing filename into the project's figures/ folder.

## Experimental units and seeds

Each row of designs.csv specifies the vector, deadline, sample count, error allocation, production window and seed range for an EDF scenario. In a setting, all policies share training counts and exogenous slot-device draws. Within that set, use the same seed resampling weights for paired contrasts. Shared seed families across loads are intentional. Comparisons across unrelated profiles are descriptive. Bootstrap samples are multinomial counts on complete seeds. The same weights apply to every method within the comparison. Intervals use NumPy's default linear quantiles at 0.025 and 0.975. Counts of defined replicates appear with the N suffix for the EDF estimates. A degenerate interval with no events does not establish zero risk.

| Series | Seed specification |
|---|---|
| Original two-link replay | 348101 through 349100, legacy indexed potential outcomes |
| Original scaling | 2348101 through 2348400, archived counts |
| Matched EDF and drop | All ranges in designs.csv, 1,000 seeds for primary cases and 300 for scaling. NumPy default_rng. Bootstrap uses first seed plus 2,900,000 |
| Two-link planned controller | 9600000 through 9609999 for reference, 9610000 through 9619999 for stronger, 9620000 through 9629999 for weaker. Bootstrap uses first seed plus 30 |
| Eight-device training | 9900000 through 9900999 for reference, 9910000 through 9910999 for stronger, 9920000 through 9920999 for weaker. Bootstrap uses first seed plus 200 |

The matched EDF simulation generates the count of training-period arrivals directly from its binomial law since no packets can enter service then. For different planned allocations, the controller and eight-link simulations use prefix-coupled probe sequences and full absolute arrival tapes. The first controller checks used 1,000 seeds per profile. The archived 10,000-seed results include these prefixes. Allocation was determined analytically with no Monte Carlo ranking or stop rule for significance. All reported simulation contrasts are exploratory.

## Reading the data

In aggregate.csv, service is delivered/offered, postService is delivered/post-training arrivals, admission is admitted/offered, exhaustion is failed/admitted and unsafeShare is unsafe/admitted. A commitment is unsafe if its analytical risk exceeds the target, irrespective of the outcome. Fields anyClosed, allClosed, anyUnsafe and missCoverage are counts of seeds. nClosed counts closed link records and m is the sum of device counts in the aggregate. For a change, pre and post risk counts refer only to packets whose full deadline window falls on one side of the change. Initial risks in the per-device export are evaluated under training probabilities. For post-change risks use drift.csv. The legacy shortfall field is a constant placeholder. See scalability/audit.py for a separate packet ledger covering all eight fixed-link CP settings. The independent all-NACK audit is in checks.json.

The controller names balanced, access05, free05, equal01, free01 and access01 denote the six rows of Table I, in that order. The controller can select a larger commitment than the minimum. For two-device exact calculations K is integrated over independent binomial records. The optimal column in design_frontier.csv assumes the fixed reference and all permitted actions. The EDF column evaluates the same selected counts with greedy service. In robust.csv, nominal averages the endpoint planning values, achieved evaluates their maximizing policy at the true profile, coveredLower weights the planned values only on simultaneous coverage and envelope uses full information for the same CP floors. In control_decomposition.csv, the residual equals the simulation mean minus the conditional service expectations reweighted by empirical floor frequencies. The corresponding standard error is computed on independent seed residuals.

In network.csv, individual uses minimum counts for a per-device opening chance of 0.90, matched uses the identical 438-probe budget distributed as evenly as possible, equal90 uses 840 probes and equalNear is an extra 440-probe sensitivity. In the scaling series, fixed means aggregate rate 0.70 with error 0.05/m, constant fixes both aggregate load and error at 0.05/64 per device, and stress uses rate 0.15 per device. The offered and post-training denominators differ deliberately.

## Scope of verification

The state and controller formulas are in the manuscript. COMPARISONS.md explains the source algorithms, every adaptation, treatment of ties, matched observation streams, fields and added seed ranges. The code uses floating-point tails checked against a separate decimal recurrence for the reported CP cutoffs. The Decimal comparison covers the specified configurations and does not constitute interval arithmetic for arbitrary parameter values. The theoretical proof uses exact arithmetic. Timing measurements describe the supplied Python kernels on the original host. They do not include radio latency. The radio observations are secondary data.

All CSV.GZ files are gzip-compressed CSVs and can be read directly with pandas.read_csv. See manifest.json for the delivered file inventory, hashes and versions.

## Journal extension

Run python reproduce.py independent_audit for a fresh integer check of the Bellman controller and an independent convolution of the gate distributions. The outputs are controller_audit.json and audit_frontier.csv. The exact action checks cover the two-link reference with equal 0.35 arrival probabilities. The other two arrival vectors are additional allocation checks. Binomial sums and final objective comparisons use numerical arithmetic.

Run python reproduce.py replay_blocks to recompute all measured outcomes from field_inputs.csv, check field_blocks.csv and solve the ex ante allocation program in quota_mixture.csv. The dual prices give a numerical upper bound. The all stage includes both checks. The baseline validation section of the manifest refers to the inherited 118 data files.

Source for radio observations: Tuset-Peiró et al., Data 5(3), 64 (2020), https://doi.org/10.3390/data5030064. Raw data remain at https://github.com/wine-uoc/wisun_traces/tree/66c350d88d28fa39516fbc90722bdd3d9930d991 . Run python reproduce.py field with Internet access to reconstruct the statistics from those CSVs. The published inputs used the GitHub file connector to read the same first 35,000 lines including the header of each file. The optional URL downloader uses the same selection. Each link has 9,940 report indices from July 31 through August 6, 2019 inclusive. Take the first 38 complete blocks of 256. The final 212 are dropped. For each sensor, modulation and block, train1 to train3 count successes within each retry prefix on the first 128 reports. last1 to last3 use only the final 42 training reports. test1 to test3 use the next 128. A nonempty modulation RSSI field marks reception. Missing repetition rows are filled with failure (fill 0) or success (fill 7 for all three modulations). Neither convention recovers unobserved physical causes. The two versions share records. The 1,254 blocks are dependent across time, nodes and modulations.

CP and MLE use training first attempts. Prefix uses complete triples, prefix42 uses 42 triples, and three always commits three attempts. The output field reserved counts committed opportunities, not actual airtime. Gate closure yields zero eligible reports and undefined exhaustion. Aggregation pools counts. The measurement diagnostic includes neither queue competition nor training airtime. These ratios cannot be compared directly with simulated full-horizon delivery.

## Mobile contacts
After installing requirements.txt, run these two commands from this directory separately from the original reproduction workflow.

    python mobility/passby.py
    python mobility/figure.py

The first regenerates contacts.csv.gz, means.csv and paired.csv in mobility. The second verifies accounting, paired traffic, known-probability safety and shared initial deliveries, then builds Mobility_Contact.pdf. The simulator also checks every remaining deadline after each attempt and requires empty queues at all zone boundaries. See the supplementary contact section for assumptions. Case pass denotes strong variation, mild denotes mild variation and flat denotes constant probabilities. A 48 m passage in 10 ms slots gives speed 4800/slots in m/s. Zone index is the integer slot index divided by one third of the contact length, rounded down. No physical measurements enter this experiment.

Each seed 0 through 999 is combined with 41719 and the contact length. Profiles reuse the same arrays. Each row is one policy on one contact. The 66000 rows represent 12000 scenario contacts with paired policies, including Front only for 960 and 1920 slots. Service counts all non-probe slots, openSlots counts those with any qualified link. Attempts count actual transmissions. TrainingLoss, closed and capacity partition rejected packets. Unsafe counts accepted packets whose conditional risk exceeds the target, failed counts realized failures. Inbound, center and outbound count timely deliveries by zone. Timely is the mean per-contact delivery percentage. UnsafePct and failedPct are pooled percentages of admissions. Paired.csv gives Refresh minus comparator, in deliveries per 100 arrivals, with pointwise 95% paired t intervals.
