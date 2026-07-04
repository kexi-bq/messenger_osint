# WhatsApp analysis

## What this layer checks

- Monthly Google Trends search-interest for `WhatsApp` in Russia.
- Weekly Google Trends index for the query `блокировка WhatsApp` already collected in the MAX information-background layer.
- Reference-window comparisons around major restriction dates from the main timeline.

## Important limitation

- The project does **not** have a confirmed WhatsApp block event in the main timeline comparable to Instagram or Discord.
- Because of that, this layer is an analysis of search-interest and information background, not a direct before/after block analysis for WhatsApp itself.
- The standalone `WhatsApp` series was fetched separately from the main grouped Google Trends file, so its absolute index level should not be directly compared to grouped series by level.

## Main facts

- Peak month for the `WhatsApp` query in this layer: `2022-10-01` with monthly index `100.0`.
- Peak week for the `блокировка WhatsApp` query in this layer: `2025-08-17` with weekly index `100.0`.
- Around `2020-06-18` (`Telegram` / `unblock`), the 6-month mean Google Trends index for `WhatsApp` changes from `51.167` to `62.500` (`22.1%`).
- Around `2018-04-13` (`Telegram` / `court_order`), the 6-month mean Google Trends index for `WhatsApp` changes from `31.000` to `36.167` (`16.7%`).
- Around `2018-04-16` (`Telegram` / `block`), the 6-month mean Google Trends index for `WhatsApp` changes from `31.000` to `36.167` (`16.7%`).

## How to read this

- If the `блокировка WhatsApp` line spikes, that means search interest in that phrase increased, not that a block is proven by this dataset.
- If the `WhatsApp` service query moves around restriction dates, that shows temporal coincidence in search-interest, not causality.
- This layer is best used as a supplementary comparison next to the existing MAX/Telegram/service-restriction blocks.

## Files

- `data/whatsapp_google_trends_monthly.csv`
- `tables/whatsapp_event_comparison.csv`
- `graphs/google_trends_whatsapp.png`
- `graphs/whatsapp_vs_block_query.png`
- `graphs/google_trends_whatsapp_dashboard.html`
- `graphs/whatsapp_vs_block_query_dashboard.html`