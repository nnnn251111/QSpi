# Validation scope

## Source evidence

The local operational documents record candidate recall/selection/tracking checks on 27 development/reserved replays, lossless prepared-head RGB checks, real-batch policy validation and causal train/deploy preprocessing checks. These are historical small-sample checks, not independent pixel ground truth or an unseen-scene success-rate estimate.

The RGB RTC source includes offline chunk comparisons and no-hardware service-path checks. They do not establish post-fix long-duration physical-robot stability or a paired legacy/async/RTC task-success improvement.

## Publication

The publication is sourced from the local frontend and deployment implementation. It separates the 2 Hz segmented observation route from the RGB guided RTC route, externalizes machine-specific configuration and excludes private selector/policy weights.

`PUBLICATION_CHECKS.md` records tests performed on this prepared copy. Weight loading, full training and physical execution are separate and were not performed for publication. A trained selector and matching policy are required to reproduce inference.
