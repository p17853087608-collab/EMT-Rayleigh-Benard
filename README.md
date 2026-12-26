# Eigen microstate theory of phase transitions and heat transport in two-dimensional Rayleigh–Bénard convection

Qingao Fan, Xu Li and Tingting Xue · Kunming University of Science and Technology

## Reproduce the paper from processed data

Use Python 3.12 in a fresh virtual environment. Run the following commands from the repository root. No cluster account, GPU or original snapshot directory is needed for these checks.

```sh
python -m pip install -r requirements.txt
python verify.py
python rebuild_figures.py
python verify.py --figures
```

The quick check tests the six scales for 228 baseline cases, quarter ranks, 90 prescribed starts, 45,000 modal records, 33 transport pairs and the 26-state heat decomposition. The rebuild uses a temporary directory and produces 28 PDF assets in `rebuilt/` for nine main figures and 18 supplementary figures. Figure S15 uses two assets. Reference PDFs in `figures/` are read only by the optional comparison. The old spatial panel archive is ignored. The strict comparison checks page geometry, text and 144 dpi pixels. Font or rendering differences on other systems can affect the last test even when numerical checks agree. Tested with CPython 3.12.3 on Windows.

Use [the figure and table index](SOURCE_DATA.tsv) to locate inputs relative to `source_data/`. A path beginning with `heat_budgets/` or `spectra_and_projections/` denotes the corresponding ZIP archive under `source_data/`, inside its source_data folder. CSV headers give variable names. Read NPZ with numpy.load and allow_pickle=False. Monitor files 1e1 through 1e10 contain the actual step, RMS speed u and bulk Nusselt number nu. Divide step by 17753 to obtain nominal free-fall time. The wall_ files contain the wall average and normalized angular momentum for 1000–6000 free-fall times. No time decimation is used.

The three field components are RMS normalized separately at each scale. Use the full-ensemble weights W_k = sigma_k²/(3 N_f N_t) in normalization_comparison.csv. Retained-spectrum probabilities tilde_W_k = W_k/C500 are used for entropy. The solver pipeline's energy_fraction.npy uses the retained denominator. Apply full_ensemble_weights.py to obtain full_weights.npy. Historical panel inputs, intermediate plots, and archived CSV files may use retained weights or older numbering. Use the root commands for the published layout and the index for the displayed values.

## Simulations and optional upstream analysis

The two HIP programs require a Linux ROCm environment with MPI development headers. This example uses Open MPI. The small example demonstrates file layout only.

```sh
cd solver
hipcc RBC.hip $(mpicxx --showme:compile) $(mpicxx --showme:link) -O3 -o RBC
mkdir -p Para Flow
cp parameter.example.ini Para/parameter.ini
./RBC
cd ..
python analysis/pod_pipeline.py --flow_dir solver/Flow/example --output_dir svd_output --n_components 500 --power_iter 2 --oversampling 10 --random_state 42 --rg_coefficient 1
python analysis/full_ensemble_weights.py svd_output
```

For production use 1026 × 1026 nodes including walls, block averaging by 4, Pr = 0.71 and Ma = 0.1. Use separate output directories for block sizes 1, 2, 4, 8, 16 and 32. Pass inclusive snapshot indices with --t_start and --t_end. For example the baseline at Ra = 10⁷ uses 20001–120000 and prescribed starts use 0–99999. A zero endpoint is interpreted literally.

Compile RBC_restart.hip in place of RBC.hip for prescribed starts. Use parameter.restart.example.ini as the target parameter template. Generate a full-resolution seed with downsample 1, t_start 1, t_end 2000, interval 0.05, warmup 1 and no init_file line. Use Ra = 10⁶ for the stacked rolls (thermal_39984T.bin) or 2 × 10⁶ for the single roll (thermal_39964T.bin). Check the roll pattern before using the frame as solver/seed.bin. Original SHA-256 digests are in solver/seed_checksums.txt. A requested restart now exits on read failure to avoid quietly initializing a zero-field run. Successful initialization retains the archived equations. Use a fresh run directory. Production runs require substantial storage and GPU resources.

Run `python analysis/transport/code/stage1_heat.py` for a synthetic heat-budget check. The optional cluster scripts require external full-resolution inputs and the original run layout. Set EMT_PROJECTS to the parent of the numbered run folders (13, 16 and 18), and EMT_GRID to the grid project containing runs/1e10_g2048. The processed-data checks above bypass those dependencies. The full time series of raw fields was not retained due to storage limits. Two seed frames are outside this release. GPU compilation and a complete DNS rerun were not tested in the Windows packaging environment. Bitwise reproduction of a new turbulent trajectory is not assumed.

## Reuse

Code is licensed under [MIT](LICENSE). Processed data and scientific figures are licensed under [CC BY 4.0](LICENSE-DATA.txt). Attribute Qingao Fan, Xu Li and Tingting Xue, cite the repository version and indicate changes. See CITATION.cff.

Correspondence: lixucn@kust.edu.cn and tingtingxue@kust.edu.cn.
