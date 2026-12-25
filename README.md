# Eigen microstate theory of Rayleigh–Bénard convection

Numerical simulation, eigen microstate analysis and processed figure data supporting the work of Qingao Fan, Xu Li and Tingting Xue.

## Contents

| Directory | Contents |
|---|---|
| solver | Original HIP lattice Boltzmann solver, with comments removed, and a small example input |
| analysis | Original snapshot SVD/RG pipeline and a utility for full-ensemble weights |
| source_data | Processed data, spatial modes, archived vector panels, analysis and plotting scripts |
| figures | Vector figure files from the frozen manuscript |
| requirements.txt | Python dependencies used in the plotting check |

## Simulation

The solver uses HIP and includes MPI headers. Build on a Linux system with an appropriate ROCm/HIP compiler and MPI development installation. For Open MPI, a typical command is:

```sh
hipcc RBC.hip $(mpicxx --showme:compile) $(mpicxx --showme:link) -O3 -o RBC
mkdir -p Para Flow
cp parameter.example.ini Para/parameter.ini
./RBC
```

The example is a small input for checking the workflow, not a production case. The production setup uses 1026 × 1026 lattice nodes (including walls), block averaging by 4, Pr = 0.71 and Ma = 0.1. The nominal production interval extends to 6000 free-fall times, with analysis of the final 100,000 snapshots. Follow the manuscript's numerical protocol for specific cases. The provided solver is the supplied core implementation; a separate prescribed-initial-field restart implementation is not included in these two supplied source files. HIP/MPI compilation and simulation have not been tested in the Windows preparation environment.

## Eigen microstate analysis

Install the Python dependencies and run the pipeline on generated snapshots.

```sh
python -m pip install -r requirements.txt
python analysis/pod_pipeline.py --flow_dir solver/Flow/example --output_dir svd_output --n_components 500 --power_iter 2 --oversampling 10 --random_state 42 --rg_coefficient 1
python analysis/full_ensemble_weights.py svd_output
```

For the standard six coarse-graining scales, use rg_coefficient = 1, 2, 4, 8, 16, 32 and a distinct output directory for each. Select the analysis window with t_start and t_end when necessary; these options select snapshot file indices.

The original SVD pipeline divides squared singular values by the sum of retained squared singular values when writing energy_fraction.npy. In the subsequent manuscript analysis, the weights were recalculated using the complete normalized ensemble. For three separately space–time RMS-normalized fields, the denominator is 3 N_f N_t, so W_k = sigma_k² / (3 N_f N_t). The new full_ensemble_weights.py utility reproduces this convention using the saved dimensions and singular values. The retained-spectrum probability is W_k/C500. Entropy in the paper is computed from the retained spectrum normalized in this manner. The original energy_fraction.npy and the new full_weights.npy therefore have different meanings.

## Figure data and reproduction

```sh
python rebuild_figures.py
```

This runs weights_check.py, scan.py, comparison_checks.py and plates.py in manuscript order. It recomputes the numerical checks and redraws the figures produced by these scripts. The original vector artwork supplied with the repository is used for certain streamlines, time trajectories and unchanged diagrams. The complete original figure set is provided in figures/ for inspection. Other individual plotting scripts are retained as supporting historical implementations; running them separately may regenerate older layouts. In particular, ensemble.py is an illustrative reconstruction script and does not replace the frozen Fig. 1.

| Main figure | Principal source files in source_data |
|---|---|
| 1 | rbc_ra1e7_modes10.npz; frozen fig1.pdf |
| 2 | normalization_comparison.csv, baseline_audit.csv, velocity_variances.csv |
| 3 | normalization_comparison.csv, spatial_panels.zip |
| 4 | normalization_comparison.csv, spatial_panels.zip |
| 5 | normalization_comparison.csv, remote_proj.csv, leading_fields.npz |
| 6 | normalization_comparison.csv, spatial_panels.zip |
| 7 | paired_EMT.csv, topology.csv, paired_0init45.csv |
| 8 | frozen signed.pdf; paired_moments_full.csv, heat_modes.csv |
| 9 | order_transport.csv, heat_modes.csv, local_currents.npz, truncation_sweep.csv, heat_budgets.zip |

Processed data also include full eigenweight scans at six spatial scales, modal statistics, normalization and RMS diagnostics, temporal-window statistics, grid-resolution checks and the paired transport budgets. The embedded CSV/NPZ files in heat_budgets.zip and spectra_and_projections.zip retain their historical filenames and conventions. The outer CSV files use the manuscript conventions. The baseline contains 228 zero-field cases and 45 prescribed-start pairs (including 33 paired cases in the main comparison window).

Raw instantaneous flow snapshots are unavailable for distribution because they were deleted after analysis due to storage limitations. Some original spatial/temporal illustration inputs are consequently available only as frozen vector panels. The repository supports reproduction of the retained analysis and the numerical plotting workflow; it does not reconstruct deleted snapshots.

Correspondence: lixucn@kust.edu.cn and tingtingxue@kust.edu.cn.
