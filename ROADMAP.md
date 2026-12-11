# Roadmap

This file is the source of truth for progress. Work is split into slices. Each session works on
one slice and marks it done here when it finishes.

## Slices

- [x] S0 Repository foundation
- [x] S1 Distributions and sampling core (seeded RNG, Monte Carlo, Latin hypercube)
- [x] S2 Declarative model schema and data sources (CSV, Parquet)
- [x] S3 Simulation runner and result statistics (percentiles, convergence)
- [x] S4 Correlated inputs (rank correlation, copulas)
- [x] S5 Distribution fitting from data
- [x] S5b Fitting follow-ups (negative binomial, metalog)
- [x] S6 Sensitivity analysis (tornado, variance based)
- [x] S7 Decision trees
- [x] S7b Simulated decision trees
- [x] S7c Influence diagrams
- [x] S8 Optimization (deterministic)
- [x] S9 Optimization under uncertainty
- [x] S10 Schedule and cost risk
- [x] S10b Schedule import (MSPDI XML, XER)
  - [ ] Verify both readers against real exports
- [x] S11 Statistics and regression
- [x] S11b Forecasting
- [x] S11c Stable forecast method selection
- [x] S11d Test suite speed and kernel pin removal
- [x] S12 Tabular prediction
- [x] S13 CLI
- [x] S14 MCP server for AI agents
- [x] S15a Charts and HTML reports
- [x] S15b-prep Version support and browser compatibility
- [x] S15b-scale Data scale fixes
- [x] S15b-scale2 Fit and train speed on large tables
- [x] S15b-1 Web app shell with the browser engine
- [x] S15b-2 Model editor and simulation screen
- [x] S15b-2b Form based model editor
- [x] S15b-2c Distribution preview and correlation form
- [x] S15b-2d Input from estimates (percentiles to a distribution)
  - [ ] Fit triangular and PERT within hard limits (now offered only when their free fit is inside)
- [x] S15b-3 Results: sensitivity, charts, report download
  - [ ] Stability: draw the band of the chosen tolerance and the chart of the 90th percentile (now the mean, with the 1 % band)
  - [ ] export_samples and convergence on the command line and the MCP server (now library and web only)
- [x] S15b-4a Data files: attach, inspect, describe
- [x] S15b-4b Fit a column and use it as a model input
  - [ ] Close fits of data: the engine has no rule for them (the close rule is for estimates), so no candidate is labelled close
  - [ ] Keep the Form view's undo history when switching to the Text view and back (it starts again now)
  - [ ] Fit speed in the browser: one column of the 30 MB CSV takes about 20 s (above the 15 s aim), mostly the families without a closed form fit
- [x] S15b-5a Decision tree screen
  - [ ] Form editor for decision trees (text only now)
  - [ ] Influence diagrams in the web app (a diagram file opens in the model screens, which say they run models only)
  - [ ] Tree simulation, sensitivity to a parameter, risk tolerance and parameter overrides in the tree screens (command line and library only now)
- [x] S15b-5b Schedule screen
  - [ ] Form editor for schedules (text only now)
  - [ ] A target finish date in the Risk tab (the target is a duration in working days now)
  - [ ] Sensitivity of the finish to the tasks and risks (rank regression) in the schedule screens (command line and library only now)
  - [ ] Import of plans from other tools (MSPDI, XER) in the web app (command line and library only now)
- [x] S15b-6a Local engine: `kerteriz ui` serves the same web app against the installed Python
  - [ ] The `stats`, `predict` and `sobol` extras in the screens with the local engine (the commands run, no screen uses them)
- [x] S15b-6b Local engine follow-ups: the site in the wheel, release steps, crashed work folders, a path remembered across a reload, a 1.5 GB file measured
  - [ ] Keep a table read by the local engine between commands: each Data tab step on the 1.5 GB CSV reads the file again (25 to 34 s a step, docs/ui.md)
  - [ ] A wheel built from the source distribution has no web app (documented; the wheel is the supported install). Building it from the source distribution would need Node in the build
  - [ ] Work folders left by a crashed session of the S15b-6a version have no lock file and are left; delete them by hand
- [ ] S16 Spreadsheet import
- [ ] Chunked simulation with streaming statistics (beyond about 1e7 samples)
- [x] Housekeeping: removed merged branches, made the web app publish on every change to main, updated the workflow actions, prepared the 0.1.0 release and added developer notes

## Working rules

- One slice per session.
- Commit per logical unit of work.
- Tests are required for every slice.
- Use plain, topic based file names.

## Windows

No known failures: every check passes on a Windows checkout. See the Windows notes in
[docs/development.md](docs/development.md#setting-up).
