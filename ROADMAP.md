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
- [ ] S15b-4 Data files and fitting
- [ ] S15b-5 Decision trees and schedules
- [ ] S15b-6 Local engine (kerteriz ui)
- [ ] S16 Spreadsheet import
- [ ] Chunked simulation with streaming statistics (beyond about 1e7 samples)
- [x] Housekeeping: removed merged branches, made the web app publish on every change to main, updated the workflow actions, prepared the 0.1.0 release and added developer notes

## Working rules

- One slice per session.
- Commit per logical unit of work.
- Tests are required for every slice.
- Use plain, topic based file names.

## Windows

- tests/test_mcp_server.py (4 tests) and tests/test_docs_cli.py (2 tests): `symlink_to` fails with WinError 1314 (creating a symbolic link needs a privilege an ordinary user lacks)
- `npm run lint` in web/: Prettier reports 70 files, because a checkout with `core.autocrlf=true` has CRLF line endings
- `npm run e2e` in web/, e2e/results.mjs: "the model download is not the text that ran", with the examples checked out with CRLF line endings
