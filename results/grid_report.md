```
grid analysis: results/grid_benchmark.csv, results/grid_disch.csv
primary endpoint: KGE_nit | MMD: 0.01


==============================================================================
##### scenario: benchmark   (20 rows, 5 seeds)
==============================================================================

=== data check ===
rows: 20 | seeds: [1000, 1001, 1002, 1003, 1004] | duplicate (study,trial,loss,seed) rows: 0
distinct seeds per cell x loss:
cell         euclidean  mse
-----------  ---------  ---
C_EUC (t16)  5          5  
C_MSE (t44)  5          5  
NaN in KGE_nit: 0

=== 2x2 cells: KGE_nit (mean +/- sd over seeds) ===
cell         n_mse  mse_mean  mse_sd  n_euc  euc_mean  euc_sd
-----------  -----  --------  ------  -----  --------  ------
C_MSE (t44)  5      0.5917    0.0133  5      0.5897    0.0214
C_EUC (t16)  5      0.5858    0.0259  5      0.6021    0.0126

=== as deployed (diagonal) vs crossed loss: KGE_nit ===
pair      cell / loss              mean    delta  
--------  -----------------------  ------  -------
diagonal  C_MSE (t44) / mse        0.5917         
diagonal  C_EUC (t16) / euclidean  0.6021  +0.0104
off-diag  C_MSE (t44) / euclidean  0.5897         
off-diag  C_EUC (t16) / mse        0.5858  -0.0039
Q2 (as deployed) diagonal delta = +0.0104
both deltas are confounded with config selection: each config was tuned under the loss it is scored with
the causal estimate is the row-wise contrast below (Q1), not this number

=== marginal means: KGE_nit ===
by loss (pooled over configs and seeds):
loss       mean    sd      n 
---------  ------  ------  --
euclidean  0.5959  0.0178  10
mse        0.5888  0.0197  10
by config (pooled over losses and seeds):
cell         mean    sd      n 
-----------  ------  ------  --
C_EUC (t16)  0.5940  0.0210  10
C_MSE (t44)  0.5907  0.0169  10
loss main effect (EUC - MSE), pooled: +0.0071

=== within-config paired contrast: KGE_nit, EUC - MSE ===
positive = Euclidean arm better (RMSE/MSE/MAE are flipped)
cell                      n  mean_diff  sd      95% CI              median   EUC>MSE  sign_p  wilcox_p
------------------------  -  ---------  ------  ------------------  -------  -------  ------  --------
C_EUC (t16)               5  +0.0163    0.0286  [-0.0192, +0.0518]  +0.0264  4/5      0.3750  0.4375  
C_MSE (t44)               5  -0.0020    0.0183  [-0.0248, +0.0207]  +0.0023  3/5      1.0000  0.8125  
pooled (mean of configs)  5  +0.0071    0.0205  [-0.0184, +0.0326]  +0.0138  4/5      0.3750  0.6250  
note: n=5 paired seeds -> smallest attainable two-sided Wilcoxon p is 0.0625; p<0.05 is unreachable by construction.

=== decision rule on KGE_nit (plan section 8) ===
  pooled seed sigma (within-cell) : 0.0191
  pooled median paired difference : +0.0138
  pooled mean   paired difference : +0.0071
  per-config differences          : C_EUC (t16): median=+0.0264, mean=+0.0163, C_MSE (t44): median=+0.0023, mean=-0.0020
  [1] same sign at all configs    : FAIL  (median +, mean mixed)
  [2] |median diff| > sigma       : FAIL  (0.0138 vs 0.0191)
  [3] |median diff| > MMD         : PASS  (0.0138 vs 0.01)
  VERDICT: NO WINNER - and note that sign agreement itself is
           not robust: the means and the medians disagree, so
           'no interaction' cannot be established either. Report
           both rows with the per-seed differences.
  Reminder: never compare study.best_value across loss arms (different scales).

(secondary endpoint KGE == primary here: every target is nitrate, so the block is omitted)

=== per-target KGE by cell (mean over seeds) ===
             KGE_NF_nit  KGE_SHA_nit  KGE_TTP_nit  target_median  values_used
cell                                                                         
C_EUC (t16)      0.2299       0.7725       0.7794         0.7725           30
C_MSE (t44)      0.2148       0.7984       0.7589         0.7589           30
no NaN in any per-target column (all targets scored)
per-target contrast (EUC - MSE), over all cells and seeds:
target       n   mean_diff  median_diff  EUC>MSE
-----------  --  ---------  -----------  -------
KGE_NF_nit   10  -0.0025    -0.0086      4/10   
KGE_SHA_nit  10  -0.0012    +0.0067      5/10   
KGE_TTP_nit  10  +0.0251    +0.0178      5/10   

=== per-target NSE by cell (mean over seeds) ===
             NSE_NF_nit  NSE_SHA_nit  NSE_TTP_nit  target_median  values_used
cell                                                                         
C_EUC (t16)     -0.1253       0.8435        0.633          0.633           30
C_MSE (t44)     -0.2049       0.8560        0.615          0.615           30
no NaN in any per-target column (all targets scored)
per-target contrast (EUC - MSE), over all cells and seeds:
target       n   mean_diff  median_diff  EUC>MSE
-----------  --  ---------  -----------  -------
NSE_NF_nit   10  -0.1126    -0.1056      3/10   
NSE_SHA_nit  10  +0.0068    +0.0157      7/10   
NSE_TTP_nit  10  +0.0249    +0.0203      8/10   

=== training length (epochs_used) by cell x loss ===
                       mean   std  min  max
cell        loss                           
C_EUC (t16) euclidean   8.6  1.67    7   11
            mse         9.0  3.08    6   14
C_MSE (t44) euclidean   9.2  2.95    7   14
            mse         9.8  1.48    8   12
(each arm early-stops on its own val metric -> unequal effective training; report it)

=== winner's curse: study value vs fresh-seed val loss ===
(fresh runs use the same loss the study was tuned under; the two objective scales are not comparable)
cell         study_value  fresh_val_loss  fresh_sd  offset   ratio
-----------  -----------  --------------  --------  -------  -----
C_EUC (t16)  0.0303       0.0345          0.0025    +0.0041  1.14 
C_MSE (t44)  0.0410       0.0489          0.0031    +0.0079  1.19 
(study_value = single-seed tuning objective; the fresh columns are the honest numbers)

==============================================================================
##### scenario: disch   (48 rows, 8 seeds)
==============================================================================

=== data check ===
rows: 48 | seeds: [1000, 1001, 1002, 1003, 1004, 1005, 1006, 1007] | duplicate (study,trial,loss,seed) rows: 0
distinct seeds per cell x loss:
cell         euclidean  mse
-----------  ---------  ---
C_EUC (t36)  8          8  
C_EUC (t60)  8          8  
C_MSE (t42)  8          8  
NaN in KGE_nit: 0

=== 2x2 cells: KGE_nit (mean +/- sd over seeds) ===
cell         n_mse  mse_mean  mse_sd  n_euc  euc_mean  euc_sd
-----------  -----  --------  ------  -----  --------  ------
C_MSE (t42)  8      0.6370    0.0210  8      0.6618    0.0229
C_EUC (t36)  8      0.6125    0.0250  8      0.6270    0.0270
C_EUC (t60)  8      0.6834    0.0089  8      0.6603    0.0287

=== as deployed (diagonal) vs crossed loss: KGE_nit ===
pair      cell / loss              mean    delta  
--------  -----------------------  ------  -------
diagonal  C_MSE (t42) / mse        0.6370         
diagonal  C_EUC (t36) / euclidean  0.6270  -0.0100
off-diag  C_MSE (t42) / euclidean  0.6618         
off-diag  C_EUC (t36) / mse        0.6125  -0.0493
Q2 (as deployed) diagonal delta = -0.0100
both deltas are confounded with config selection: each config was tuned under the loss it is scored with
the causal estimate is the row-wise contrast below (Q1), not this number

=== marginal means: KGE_nit ===
by loss (pooled over configs and seeds):
loss       mean    sd      n 
---------  ------  ------  --
euclidean  0.6497  0.0300  24
mse        0.6443  0.0354  24
by config (pooled over losses and seeds):
cell         mean    sd      n 
-----------  ------  ------  --
C_EUC (t36)  0.6197  0.0262  16
C_EUC (t60)  0.6719  0.0237  16
C_MSE (t42)  0.6494  0.0248  16
loss main effect (EUC - MSE), pooled: +0.0054

=== within-config paired contrast: KGE_nit, EUC - MSE ===
positive = Euclidean arm better (RMSE/MSE/MAE are flipped)
cell                      n  mean_diff  sd      95% CI              median   EUC>MSE  sign_p  wilcox_p
------------------------  -  ---------  ------  ------------------  -------  -------  ------  --------
C_EUC (t36)               8  +0.0145    0.0255  [-0.0068, +0.0358]  +0.0244  6/8      0.2891  0.1953  
C_EUC (t60)               8  -0.0231    0.0294  [-0.0476, +0.0015]  -0.0301  2/8      0.2891  0.0781  
C_MSE (t42)               8  +0.0248    0.0364  [-0.0057, +0.0552]  +0.0279  6/8      0.2891  0.1484  
pooled (mean of configs)  8  +0.0054    0.0165  [-0.0084, +0.0192]  +0.0030  4/8      1.0000  0.5469  

=== decision rule on KGE_nit (plan section 8) ===
  pooled seed sigma (within-cell) : 0.0232
  pooled median paired difference : +0.0030
  pooled mean   paired difference : +0.0054
  per-config differences          : C_EUC (t36): median=+0.0244, mean=+0.0145, C_EUC (t60): median=-0.0301, mean=-0.0231, C_MSE (t42): median=+0.0279, mean=+0.0248
  [1] same sign at all configs    : FAIL  (median mixed, mean mixed)
  [2] |median diff| > sigma       : FAIL  (0.0030 vs 0.0232)
  [3] |median diff| > MMD         : FAIL  (0.0030 vs 0.01)
  VERDICT: CONFIG-DEPENDENT - the loss effect changes sign
           between configs. Report both rows, claim no winner.
           The pooled row's tight CI is NOT a valid inference here: averaging
           cancels the interaction, which is exactly the effect in question.
  Reminder: never compare study.best_value across loss arms (different scales).

--- secondary endpoint: KGE (all targets) ---

=== 2x2 cells: KGE (mean +/- sd over seeds) ===
cell         n_mse  mse_mean  mse_sd  n_euc  euc_mean  euc_sd
-----------  -----  --------  ------  -----  --------  ------
C_MSE (t42)  8      0.7705    0.0130  8      0.7767    0.0209
C_EUC (t36)  8      0.7536    0.0242  8      0.7667    0.0253
C_EUC (t60)  8      0.8045    0.0129  8      0.8031    0.0190

=== within-config paired contrast: KGE, EUC - MSE ===
positive = Euclidean arm better (RMSE/MSE/MAE are flipped)
cell                      n  mean_diff  sd      95% CI              median   EUC>MSE  sign_p  wilcox_p
------------------------  -  ---------  ------  ------------------  -------  -------  ------  --------
C_EUC (t36)               8  +0.0131    0.0324  [-0.0140, +0.0402]  +0.0073  7/8      0.0703  0.1484  
C_EUC (t60)               8  -0.0014    0.0221  [-0.0199, +0.0171]  -0.0028  2/8      0.2891  0.5469  
C_MSE (t42)               8  +0.0061    0.0211  [-0.0115, +0.0238]  +0.0111  5/8      0.7266  0.5469  
pooled (mean of configs)  8  +0.0060    0.0099  [-0.0023, +0.0142]  +0.0022  6/8      0.2891  0.1953  

=== per-target KGE by cell (mean over seeds) ===
             KGE_NF_nit  KGE_SHA_nit  KGE_TTP_nit  KGE_NF_disch  KGE_SHA_disch  KGE_TTP_disch  target_median  values_used
cell                                                                                                                     
C_EUC (t36)      0.2458       0.8033       0.8102        0.8838         0.9202         0.8976         0.8470           96
C_EUC (t60)      0.3919       0.8034       0.8203        0.9367         0.9249         0.9455         0.8726           96
C_MSE (t42)      0.3253       0.7855       0.8373        0.8703         0.9303         0.8929         0.8538           96
no NaN in any per-target column (all targets scored)
per-target contrast (EUC - MSE), over all cells and seeds:
target         n   mean_diff  median_diff  EUC>MSE
-------------  --  ---------  -----------  -------
KGE_NF_nit     24  -0.0035    -0.0058      10/24  
KGE_SHA_nit    24  +0.0162    +0.0175      15/24  
KGE_TTP_nit    24  +0.0034    +0.0026      13/24  
KGE_NF_disch   24  +0.0155    +0.0194      17/24  
KGE_SHA_disch  24  +0.0089    +0.0094      14/24  
KGE_TTP_disch  24  -0.0049    -0.0034      11/24  

=== per-target NSE by cell (mean over seeds) ===
             NSE_NF_nit  NSE_SHA_nit  NSE_TTP_nit  NSE_NF_disch  NSE_SHA_disch  NSE_TTP_disch  target_median  values_used
cell                                                                                                                     
C_EUC (t36)     -0.0892       0.8437       0.6216        0.9647         0.9793         0.9741         0.9042           96
C_EUC (t60)      0.1327       0.8161       0.6401        0.9793         0.9757         0.9802         0.8959           96
C_MSE (t42)      0.0677       0.8394       0.6828        0.9676         0.9862         0.9820         0.9035           96
no NaN in any per-target column (all targets scored)
per-target contrast (EUC - MSE), over all cells and seeds:
target         n   mean_diff  median_diff  EUC>MSE
-------------  --  ---------  -----------  -------
NSE_NF_nit     24  -0.0077    -0.0502      10/24  
NSE_SHA_nit    24  -0.0113    -0.0108      10/24  
NSE_TTP_nit    24  +0.0140    +0.0013      14/24  
NSE_NF_disch   24  +0.0061    +0.0053      15/24  
NSE_SHA_disch  24  +0.0011    -0.0010      11/24  
NSE_TTP_disch  24  -0.0019    -0.0009      11/24  

=== training length (epochs_used) by cell x loss ===
                        mean   std  min  max
cell        loss                            
C_EUC (t36) euclidean  11.00  2.67    7   16
            mse        12.75  3.06    9   17
C_EUC (t60) euclidean  24.75  5.15   19   32
            mse        22.62  3.81   19   30
C_MSE (t42) euclidean  17.25  7.11   10   30
            mse        17.38  9.40   10   33
(each arm early-stops on its own val metric -> unequal effective training; report it)

=== winner's curse: study value vs fresh-seed val loss ===
(fresh runs use the same loss the study was tuned under; the two objective scales are not comparable)
cell         study_value  fresh_val_loss  fresh_sd  offset   ratio
-----------  -----------  --------------  --------  -------  -----
C_EUC (t36)  0.0154       0.0231          0.0030    +0.0076  1.50 
C_EUC (t60)  0.0158       0.0179          0.0007    +0.0021  1.13 
C_MSE (t42)  0.0283       0.0302          0.0018    +0.0019  1.07 
(study_value = single-seed tuning objective; the fresh columns are the honest numbers)
```
