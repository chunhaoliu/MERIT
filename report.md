# KF-CV at report times

Implementation commit `97b6f427568ab9b3c456fb69c3021e79d7bcf68b`.

## Files changed

- `merit/statistics.py` adds the variable-step filter with measurement updates at changed-position source times.
- `scripts/evaluate.py` adds the opt-in `--kf-timestamp Q R` row. `scripts/reproduce_tables.py` prints the two reference rows and three intervals from the bundled errors.
- `results/kf_timestamp/` contains `selection.json` and the two compressed float32 test-error arrays, in the same window order as the released MERIT errors.
- `tests/test_core.py` checks fresh-report equivalence at absolute tolerance 1e-9 and checks the new table cells in both modes.
- `CONFIGS.md` and `README.md` document the reference and its evaluation flag. `report.md` records the run.

## Validation grid

Each cell is the mean 30-step horizontal displacement error in meters from the repo's `kf_ts_forecast` on raw-validation windows. The grid compares 78 pairs per site. Rows are process standard deviation `q` and columns are position measurement standard deviation `r`. `selection.json` retains the full precision.

### KBTP strict-unseen (903 windows)

Selected **q=32, r=60** at 187.166662435 m. The next two pairs tie at the displayed paper precision, with 187.166662756 m for (16, 30) and 187.166662852 m for (8, 15).

```text
  q / r            5           10           15           30           60          100
   0.03   483.435930   606.704113   650.770096   684.143788   693.574604   695.632139
   0.06   369.194199   483.436180   561.035361   650.768246   684.134076   692.133566
  0.125   292.666594   364.036898   422.805518   553.707172   647.353160   677.350071
   0.25   245.615841   292.666531   331.076005   422.808546   553.709023   629.412221
    0.5   215.010298   245.615844   270.607384   331.076177   422.820650   519.244323
      1   196.219248   215.010296   231.291519   270.607133   331.076863   394.178293
      2   187.674138   196.219249   205.900102   231.291497   270.606133   312.672693
      4   189.915677   187.674137   191.464360   205.900111   231.291413   258.584064
      8   205.108676   189.915677   187.166663   191.464356   205.900146   223.445195
     16   234.522572   205.108676   194.572964   187.166663   191.464340   201.105497
     32   285.886383   234.522572   215.471441   194.572964   187.166662   189.332334
     64   373.279926   285.886383   252.336208   215.471441   194.572964   187.873108
    128   507.558338   373.279918   317.041979   252.336208   215.471441   198.724376
```

### KAGC all (184 windows)

Selected **q=0.125, r=15** at 303.933498619 m.

```text
  q / r            5           10           15           30           60          100
   0.03   305.342938   321.212006   334.736487   350.168680   355.581488   356.673408
   0.06   304.943243   305.344871   312.565123   334.727684   350.096843   354.530130
  0.125   308.947147   305.129186   303.933499   311.561894   333.410086   346.360902
   0.25   315.369432   308.944889   306.583613   303.946785   311.608780   327.347742
    0.5   326.917853   315.390502   311.180133   306.560591   304.001191   307.996015
      1   350.353894   327.034608   319.456149   311.204190   306.472823   304.340644
      2   380.819251   350.819542   335.232615   319.890271   311.301408   307.232154
      4   421.405294   382.837704   365.287778   337.109612   321.594012   314.049762
      8   469.978931   429.905087   405.869158   373.476737   344.683269   331.737110
     16   541.351519   508.289123   484.150540   441.336893   407.259169   381.667309
     32   648.301474   628.784520   608.457077   562.208915   517.416836   485.617740
     64   777.139016   767.326466   753.943363   711.063504   652.555391   615.420745
    128   894.025398   888.009497   878.963537   843.633930   779.932163   733.691056
```

## Test results

- **KBTP strict-unseen** (949 windows) had 200.5 m ADE and 474.4 m FDE. MERIT ADE changed by **-39.9%** relative to report-time KF-CV (95% CI [-43.4%, -36.4%]).
- **KBTP all** (13,247 windows) had 184.0 m ADE and 446.4 m FDE.
- **KAGC all** (504 windows) had 178.6 m ADE, 317.5 m FDE and 716 m window-ADE P95. MERIT changed by **+18.1%** for ADE (95% CI [+0.6%, +36.8%]) and **-2.8%** for P95 (95% CI [-24.9%, +27.5%]).

The paired intervals use 2,000 day-cluster draws with seed 0. All supplied test targets match at the stated precision.

## Verification

- The targeted KF equivalence test passed. `python -m pytest tests -q` had **19 passed and 1 skipped**. The existing optional Haar parity test skipped because `pywt` is absent.
- `scripts/reproduce_tables.py` and its `--bootstrap` mode reproduced **501 of 501** frozen cells in `results/paper_tables.json` and emitted all five additions.
- The opt-in evaluation row matched the bundled errors exactly on both sites. Running with and without the flag produced identical pre-existing output fields for seed 42. The port matched the prototype within 1e-9 on 100 sampled test windows per site and matched its complete test error arrays at float32 precision.
