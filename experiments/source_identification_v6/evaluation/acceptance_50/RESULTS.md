# Frozen v6 source-coordinate acceptance test

Each trial is one of four simulated mean-position sources on one of the three world axes, for a fixed query and support budget. The criterion pools all such trials with equal weight. A query can have one correct source and another outside the tolerance.

427 held-out installations, 41 robot types, 855,965 distinct physical records and 5,135,790 record–budget combinations.

## Absolute error at most 0.1580035493562464 mm

Overall 41,591,842 / 61,629,480 = 67.48692671%.

| Support observations | Hits | All source-axis trials | Percent | Installation hits | Joint hits | Payload hits | Unknown hits | Trials per source |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | 6,301,955 | 10,271,580 | 61.353317 | 1,550,388 | 1,917,420 | 2,277,307 | 556,840 | 2,567,895 |
| 16 | 6,594,614 | 10,271,580 | 64.202528 | 1,572,702 | 2,033,012 | 2,333,734 | 655,166 | 2,567,895 |
| 32 | 6,855,371 | 10,271,580 | 66.741154 | 1,590,800 | 2,109,787 | 2,385,223 | 769,561 | 2,567,895 |
| 64 | 7,089,620 | 10,271,580 | 69.021708 | 1,616,173 | 2,165,847 | 2,413,819 | 893,781 | 2,567,895 |
| 128 | 7,331,715 | 10,271,580 | 71.378649 | 1,610,169 | 2,197,950 | 2,510,326 | 1,013,270 | 2,567,895 |
| 256 | 7,418,567 | 10,271,580 | 72.224205 | 1,626,724 | 2,203,959 | 2,526,834 | 1,061,050 | 2,567,895 |

| Source | Hits | Trials | Percent |
|---|---:|---:|---:|
| installation | 9,566,956 | 15,407,370 | 62.093375 |
| joint | 12,627,975 | 15,407,370 | 81.960614 |
| payload | 14,447,243 | 15,407,370 | 93.768391 |
| unknown | 4,949,668 | 15,407,370 | 32.125327 |

## Absolute error at most 0.158004 mm

Overall 41,591,861 / 61,629,480 = 67.48695754%.

| Support observations | Hits | All source-axis trials | Percent | Installation hits | Joint hits | Payload hits | Unknown hits | Trials per source |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | 6,301,956 | 10,271,580 | 61.353326 | 1,550,388 | 1,917,420 | 2,277,307 | 556,841 | 2,567,895 |
| 16 | 6,594,617 | 10,271,580 | 64.202557 | 1,572,705 | 2,033,012 | 2,333,734 | 655,166 | 2,567,895 |
| 32 | 6,855,376 | 10,271,580 | 66.741202 | 1,590,800 | 2,109,788 | 2,385,223 | 769,565 | 2,567,895 |
| 64 | 7,089,621 | 10,271,580 | 69.021718 | 1,616,173 | 2,165,848 | 2,413,819 | 893,781 | 2,567,895 |
| 128 | 7,331,721 | 10,271,580 | 71.378707 | 1,610,169 | 2,197,951 | 2,510,326 | 1,013,275 | 2,567,895 |
| 256 | 7,418,570 | 10,271,580 | 72.224234 | 1,626,724 | 2,203,960 | 2,526,834 | 1,061,052 | 2,567,895 |

| Source | Hits | Trials | Percent |
|---|---:|---:|---:|
| installation | 9,566,959 | 15,407,370 | 62.093394 |
| joint | 12,627,979 | 15,407,370 | 81.960640 |
| payload | 14,447,243 | 15,407,370 | 93.768391 |
| unknown | 4,949,680 | 15,407,370 | 32.125405 |

Increasing the threshold added 19 accepted scalar predictions. Fresh inference matched each of the 30,744 historical strict source–axis–budget–installation counts. Results below 50% for a particular source, and simultaneous success of several components, are separate statistics.

The model and support/query conventions are those of the original 427-installation test. Source truths are synthetic conditional means. Each record appears six times because each support budget is re-evaluated on the same held query. Protocol, per-installation digests and unrounded numerator/denominator tables are in protocol.json, receipt.json and results.json.
