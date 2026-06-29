# UAV Effectiveness Feasibility Check

## Scope

- Window checked: `2025-09-18` to `2026-06-27`.
- Goal of this step: assess whether open sources are regular and structured enough to build a daily row for:
  - `launched_uav_count`
  - `intercepted_uav_count`
  - `lost_or_suppressed_count`
  - `not_intercepted_count`
- This is not a causal analysis and not an attempt to measure "accuracy".

## Sources Checked

- Command of the Air Forces of Ukraine daily summaries, primarily via public channel / social reposts.
- Ukrainian Pravda English daily reports citing Air Force summaries.
- Kyiv Independent daily reports citing Air Force summaries.
- Reuters/AP/BBC were treated as optional verification sources, not as the main extraction layer.

## Test Sample

- Saved to `data/uav_effectiveness_feasibility_sample.csv`.
- Sample size: `14` dates.
- Composition:
  - `7` random dates from the target window.
  - `3` Telegram UAV-post peak dates already identified in this project:
    - `2026-02-28`
    - `2026-03-01`
    - `2026-06-18`
  - `4` high-shutdown dates from the existing shutdown row:
    - `2025-09-18`
    - `2025-10-05`
    - `2026-02-05`
    - `2026-03-13`

## What The Check Shows

- Daily summaries appear regular enough across the checked window to support a daily series.
- The most stable fields are:
  - `date`
  - `launched_uav_count`
  - combined neutralized/intercepted count as quoted by media from Air Force summaries
- The least stable fields are:
  - separate split between kinetically intercepted vs EW-suppressed / locationally lost
  - exact "hit target" / "reached target" counts
  - sometimes reconciliation between launched, neutralized, and hit counts

## Field Stability

- `launched_uav_count`: usually explicit.
- `intercepted_uav_count`: usually available only as a combined neutralized figure.
- `lost_or_suppressed_count`: often not split out as a standalone number in stable wording.
- `not_intercepted_count`: usually derivable as `launched - neutralized`, but this remainder is not always identical to confirmed hits.
- `hit_or_reached_target_count`: appears often, but not on every day and not always in a way that closes the arithmetic exactly.

## Can It Be Parsed Automatically?

- Base extraction looks feasible with regex or rule-based parsing.
- Fully automatic extraction would still need manual quality control because wording drifts:
  - "destroyed"
  - "neutralized"
  - "shot down"
  - "suppressed by EW"
  - "locationally lost"
- Small residual discrepancies appear on several days, suggesting ongoing attacks, mixed categories, or simplified media retellings of the official summary.

## Can We Calculate Rates?

- `interception_rate`: yes, with an important caveat.
  - In practice this rate would be `neutralized / launched`.
  - That is not always a pure kinetic interception rate.
- `not_intercepted_rate`: yes, as `(launched - neutralized) / launched`.
  - But this remainder should not be treated as a direct measure of successful strikes.

## Can These Data Support Claims About "Accuracy"?

- No, not reliably.
- Reasons:
  - the public summaries do not consistently separate all outcome categories;
  - "neutralized" may include several mechanisms;
  - "not neutralized" is not always the same thing as "hit target";
  - some daily reports appear while the attack cycle is still being clarified.

## Risks And Limitations

- Official daily summaries appear regular, but field definitions are not perfectly fixed.
- Media retellings sometimes compress or paraphrase the official wording.
- Some days have small arithmetic gaps between launched, neutralized, and hit counts.
- Public data describe reported outcomes, not independently verified ground truth.
- Any future comparison with mobile-internet shutdowns would still test correlation only, not causation.

## Practical Recommendation

- A full layer is feasible if it is framed as:
  - `launched`
  - `neutralized`
  - derived `not_neutralized`
  - optional `reported_hits`
- The build should include:
  - source retention per day
  - parser confidence tags
  - manual review for discrepancy days

## Verdict

- `PARTIAL`: daily data are sufficiently regular to justify a full layer, but extraction should be semi-automatic with manual verification.
