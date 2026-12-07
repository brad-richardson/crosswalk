# Short overlaps: from 10% to 50% coverage, December 2026

**Question:** the optimizer drops a link only if it overlaps by less than 5 m **and** covers less than 10% of both lines. Should it drop more of these short links?

**Answer:** yes. The coverage limit is now 50%, and the 5 m limit is unchanged. Human `no_match` pairs in the stitched output fall by about half, and human matches found barely change (Brad's decision, 2026-12-07).

Both conditions must hold. A short road matched to a long one is safe, because it covers most of itself. So is a small share of a long road, because that is more than 5 m.

## Where the 10% came from

It was set in July 2026 (#240, #244, #245) from audited Boston groups, where junk links covered at most 7.5% of a line and real ones at least 10%. I found no test of a higher value.

## Review of the deciding pairs

67 development road pairs were labelled `match` with under 5 m of overlap and 10–50% coverage. Brad looked at all of them again ([`reviewed_pairs.csv`](reviewed_pairs.csv)):

| Coverage | No match | Unsure | Match |
|---|---|---|---|
| 10–20% | 21 | 1 | 0 |
| 20–30% | 11 | 1 | 1 |
| 30–50% | 27 | 4 | 1 |

- Both matches are footpaths. Brad wouldn't call the other 7 wrong if they were left unmatched; the exception is a footpath with nothing else it could match.
- The review wasn't blind: only pairs labelled `match` were shown.
- **Two themes (Brad):** short links across a divided road that the other network draws as a single line or just a connector, and networks that are offset from each other.

## Stitched output

12 vehicle-road cities, with the optimizer rerun for each limit. The scores filter slivers at the **old** 10% in every column, so the new rule can't hide links it drops.

| Models that never saw the city (5 seeds) | 10% | 20% | 50% |
|---|---|---|---|
| Human `no_match` pairs in the output, with the review (255) | 42.4 | 37.4 | **21.6** |
| Human matches found, with the review (485) | 83.6% | 83.6% | 82.9% |
| Wrong links on curated targets, per run | 82.0 | 81.0 | 80.6 |
| Curated links found | 81.8% | 81.8% | 81.6% |
| Edge F1 | 0.870 | 0.875 | 0.874 |

| Bundled model (has seen these labels) | 10% | 50% |
|---|---|---|
| Human `no_match` pairs in the output, with the review (255) | 15 | **2** |
| Human matches found, with the review (485) | 88.0% | 87.6% |
| Wrong links on curated targets | 89 | 86 |
| Output links | 190,229 | 187,505 |
| City roads left unmatched | 14,252 | 14,483 |

- **Part of the gain is by construction:** the reviewed pairs are the ones the new rule removes. With the labels as they were, `no_match` pairs in the output still fall from 31.2 to 21.6 of 240 (−4.0 pp [−6.3, −1.9]).
- **The rule written beforehand:** it was for 20%, with 50% as information only, and allowed human matches found to fall by 1 pp. With the old labels 50% fails it (−2.9 pp); with the reviewed ones it passes (−0.7 pp [−1.6, 0.1]).
- **Boston hardly changes.** Its 0.96 prune floor already drops these links.
- **More than half of the newly unmatched roads are in Sydney.** Many are probably roads drawn into the centre of a roundabout, where Overture stops at the circle (see the sample below).

## An exception that didn't work

**Idea (Brad):** keep a short link if there is nothing else the city line could match.

- **Simple version:** no other Overture line runs beside at least 20% of the city line. Of 234 development labels with under 5 m of overlap and 10–50% coverage, 12 qualify: 3 `match` and 9 `no_match`. The model accepts 3 of those: two right (both footpaths) and one wrong (a street).
- **Narrower version:** 50% normally, but 20% when nothing else fits. It would keep about 100 output links in the 12 cities, 71 of them in Sydney.
- 32 of those were drawn and judged by eye by Claude, not a person. 11 of the 12 from Sydney are roundabout spokes, and many of the others are short links across a divided road.

"Nothing else fits" usually means the other network has no equivalent, so these should stay unmatched. The cost is an occasional real match, such as a Toronto footpath. **Worth another look** if footpaths become a priority, as a footpath-only rule, or once junction interiors can be recognised directly.

## The 5 m limit

On top of 50%, on pair labels with the review and models that never saw the region (122 wrong and 1,480 right matches left; filtered afterwards, no optimizer rerun):

| | Extra wrong removed | Extra right lost |
|---|---|---|
| 7.5 m | 5.5 | 83 |
| 10 m | 10 | 108 |

So it stays at 5 m. But the 116 road pairs labelled `match` with 5–10 m of overlap and under 50% coverage haven't been reviewed again, and 59 of the 67 shorter ones were wrong.

## Side effects

- The SLIVER tag uses the same rule, so the review page and the labelling panel now show it on these links, and a panel choice that contains one goes to human review.
- The display-only BORDERLINE band stays at 15%. It was 1.5 times the sliver limit and has no limit in metres, so scaling it would have tagged long, real overlaps.
- mbench's filtered scores now ignore these links on both sides. They can rise without matching getting better, so don't compare them with scores from before this change.
- The versioned matching rules are unchanged: pair labels still don't reject a match on length alone, and short overlaps are resolved when stitching.
