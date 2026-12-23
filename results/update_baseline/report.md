# Update report (2026-12-23)

Series read: 168 (base 168, new 0, updated 0); passed validation: 168.

## Validation

level
warning    21

Details in `validation_issues.csv`. Errors must be fixed at the source (PIAS upload).

## Two-year outlook (persistence with empirical intervals)

Persistence (next years' yield = last observed yield) was the most accurate forecast in the paper. Intervals are quantiles of past yield changes of the same crop.

Interval backtest (last 8 origins):

       crop  horizon  forecasts  coverage95  coverage80  persistence_mae
Cafe cereza        1        216       0.958       0.856            0.106
Cafe cereza        2        216       0.894       0.750            0.209
 Calabacita        1         32       0.969       0.625            2.231
 Calabacita        2         32       0.938       0.781            2.574
     Frijol        1        464       0.985       0.907            0.067
     Frijol        2        464       0.983       0.907            0.081
 Maiz grano        1        536       0.976       0.886            0.207
 Maiz grano        2        536       0.966       0.879            0.273
Trigo grano        1         96       0.979       0.938            0.215
Trigo grano        2         95       0.989       0.958            0.261

## Trajectory

trajectory   declining  improving  stable
crop                                     
Cafe cereza         16          1      10
Calabacita           0          4       0
Frijol               2         24      32
Maiz grano           5         34      28
Trigo grano          0          4       8

## Benchmark against persistence (strict protocol)

Series with >= 13 consecutive years: 168. Verdict: **the best model ties with persistence (within 5%): keep persistence** (best model ridge, ratio t+1 1.00).

      model crop  series  mae_t1  mae_t2  ratio_t1  ratio_t2  beats_persistence_t1_pct
persistence  all     168   0.209   0.208     1.000     1.000                     0.000
      trend  all     168   0.318   0.352     1.522     1.695                    25.000
      ridge  all     168   0.209   0.249     1.002     1.197                    54.762
         rf  all     168   0.218   0.277     1.045     1.335                    36.905
        cbr  all     168   0.219   0.250     1.049     1.201                    39.286
