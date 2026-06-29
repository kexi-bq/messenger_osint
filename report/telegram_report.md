# Telegram Corpus Report

## Scope

- Period: `2025-09-18` ? `2026-06-27`.
- Posts collected: `340792`.
- UAV-tagged posts: `23672`.
- Mobile-network-tagged posts: `3557`.

## Main observations

- `uav_reports_total` vs `uav_post_count`, lag `0`: Pearson `0.491`, Spearman `0.479`, n=`283`.
- `uav_reports_total` vs `reaction_index`, lag `0`: Pearson `0.378`, Spearman `0.334`, n=`283`.
- `uav_reports_total` vs `uav_post_count`, lag `-2`: Pearson `0.248`, Spearman `0.253`, n=`281`.
- `uav_reports_total` vs `uav_post_count`, lag `-1`: Pearson `0.240`, Spearman `0.280`, n=`282`.
- `uav_reports_total` vs `uav_post_count`, lag `1`: Pearson `0.223`, Spearman `0.258`, n=`282`.
- `uav_reports_total` vs `reaction_index`, lag `-5`: Pearson `0.212`, Spearman `0.221`, n=`278`.
- `uav_reports_total` vs `uav_post_count`, lag `12`: Pearson `0.206`, Spearman `0.165`, n=`271`.
- `uav_reports_total` vs `reaction_index`, lag `-4`: Pearson `0.196`, Spearman `0.216`, n=`279`.
- `uav_reports_total` vs `reaction_index`, lag `-1`: Pearson `0.194`, Spearman `0.210`, n=`282`.
- `uav_reports_total` vs `uav_post_count`, lag `-5`: Pearson `0.190`, Spearman `0.206`, n=`278`.
- `uav_reports_total` vs `uav_post_count`, lag `-7`: Pearson `0.190`, Spearman `0.201`, n=`276`.
- `uav_reports_total` vs `uav_post_count`, lag `13`: Pearson `0.187`, Spearman `0.132`, n=`270`.

## Limitations

- Keyword tagging is lexical and may include false positives or missed paraphrases.
- Telegram post metrics reflect platform behavior, not a representative public opinion sample.
- Bootstrap and permutation tests were run in a lightweight configuration for operational speed in this run.
- Correlation does not establish causality.