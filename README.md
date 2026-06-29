# messenger_osint

I got tired of arguing with people using screenshots and opinions.

So I did what every normal person definitely wouldn't do.

I opened Excel.

Then Python.

Then Google Trends.

A few days later I somehow ended up with dozens of CSV files, court statistics, MVD reports, platform timelines, and way too many graphs.

This repository contains that research.

## What is inside?

This is an OSINT project built entirely from public sources.

Main topics:

* restrictions on major online platforms;
* public timeline of major events;
* Google Trends dynamics;
* MVD cybercrime statistics;
* court statistics;
* audience snapshots from DataReportal, Similarweb and TGStat.

## What is NOT included?

This repository intentionally does not contain everything.

Excluded:

* MAX-related research;
* mobile internet shutdown analysis;
* UAV analysis;
* video production assets;
* scripts unrelated to this topic.

Those are separate projects.

## Repository structure

```
data/       Raw and processed datasets
graphs/     Charts and interactive dashboards
report/     Methodology, summary and final report
scripts/    Data collection and analysis scripts
tables/     Comparison and correlation tables
timeline/   Event chronology
```

## Before reading the results

A few important things.

Google Trends is an index.

It does not show absolute search volume.

Some datasets are yearly.

Some are monthly.

Some are snapshots.

Mixing them without thinking is a great way to invent fake conclusions.

Correlation is also not causation.

If the data disagrees with my expectations, the data wins.

## Quick start

If you only have two minutes:

Open:

```
graphs/interactive_gallery.html
report/summary.md
report/final_report.md
```

## Why publish everything?

Because "trust me bro" is not a methodology.

If you think something is wrong, open an Issue, check the calculations, or improve the analysis.

I would honestly prefer finding an error over pretending there isn't one.

That's how research gets better.
