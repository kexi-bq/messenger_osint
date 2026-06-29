# UAV Effectiveness Partial Analysis

## Scope

- Window: `2025-09-18` — `2026-06-27`.
- This is a proxy layer based on publicly reported daily summaries by the Command of the Air Forces of Ukraine.
- `neutralized_rate` is not equal to UAV accuracy.
- `derived_not_neutralized_count` is not equal to the number of successful hits.
- The data reflect public summaries, not a full technical reconstruction of attack outcomes.
- Correlation does not prove causality.

## Coverage

- Days collected with non-null `launched_uav_count`: `277` out of `283`.
- Candidate summary posts found in the official channel: `282`.
- Confidence breakdown: `high=39`, `medium=216`, `low=28`.

## Feasibility-sample validation

- Overlapping sample dates checked: `14`.
- Exact launched-count matches vs feasibility sample: `14`.
- Exact neutralized-count matches vs feasibility sample: `14`.

## Same-day correlations

- `regions_with_shutdown` vs `neutralized_rate`: Pearson `0.234`, Spearman `0.221`, n=`255`.
- `regions_with_shutdown` vs `not_neutralized_rate`: Pearson `-0.234`, Spearman `-0.221`, n=`255`.
- `regions_with_shutdown` vs `launched_uav_count`: Pearson `0.056`, Spearman `0.132`, n=`277`.

## Strongest checked lags

- `regions_with_shutdown` vs `neutralized_rate` strongest checked lag: `-2` days, Pearson `0.244`, Spearman `0.208`, n=`254`.
- `regions_with_shutdown` vs `not_neutralized_rate` strongest checked lag: `-2` days, Pearson `-0.244`, Spearman `-0.208`, n=`254`.
- `regions_with_shutdown` vs `launched_uav_count` strongest checked lag: `-2` days, Pearson `0.146`, Spearman `0.118`, n=`275`.

## Sensitivity

- Sensitivity subsets used: `launched_gt_0`, `drop_low_confidence`, `drop_first_30d`, `winsorize_top_1pct`.
- After dropping low-confidence rows, `regions_with_shutdown` vs `neutralized_rate` stays at Pearson `0.234`, Spearman `0.221`, n=`255`.

## Answers Required By This Layer

1. Days collected from 283: `277`.
2. Confidence levels: `high=39`, `medium=216`, `low=28`.
3. Shutdowns ↔ neutralized_rate: see same-day and lag tables; any observed correlation is descriptive only.
4. Shutdowns ↔ not_neutralized_rate: see same-day and lag tables; any observed correlation is descriptive only.
5. Shutdowns ↔ launched_uav_count: see same-day and lag tables; this checks timing co-movement only.
6. This layer does not on its own establish a new causal interpretation and should be read as a proxy supplement.
7. It is not appropriate to describe this layer as measuring UAV accuracy.
8. The most important limitations are public-summary wording drift, mixed missile+UAV reports, ongoing-attack updates, and the gap between derived not-neutralized counts and confirmed hit counts.

## Main Result

- `DOES_NOT_CHANGE_MAIN_CONCLUSION`