# MBE retrieval controls at initial depth ten

Each cell gives the number of correct answers out of 1,071 and ordinary answer accuracy. Every answerer received the available facts, question stem and choices, with up to ten original passages from the initial ranking. Unparseable answers count as incorrect.

Terra generated the weighted search cues. The graph scored those cues against fields in the Qwen-extracted graph. Raw passage scoring applied the cues to the original text. The dense retriever was Qwen3 Embedding 8B. When choices were withheld from Terra, the writer received only the available facts and question stem. Its two unrecoverable queries supplied empty evidence in both matched conditions.

| Retrieval condition | Gemma 3 27B | Mistral Small 3.2 24B | Qwen3 8B | Saul 7B |
| --- | ---: | ---: | ---: | ---: |
| Graph, choices visible to Terra | 697 (65.08%) | 741 (69.19%) | 611 (57.05%) | 568 (53.03%) |
| Graph, choices withheld from Terra | 651 (60.78%) | 723 (67.51%) | 589 (55.00%) | 524 (48.93%) |
| Raw passage scoring, Terra cues from visible choices | 688 (64.24%) | 756 (70.59%) | 631 (58.92%) | 558 (52.10%) |
| Unexpanded dense, choices visible to retriever | 647 (60.41%) | 724 (67.60%) | 564 (52.66%) | 498 (46.50%) |
| Unexpanded dense, choices withheld from retriever | 656 (61.25%) | 716 (66.85%) | 555 (51.82%) | 509 (47.53%) |
| Dense, Terra cues alone, choices visible to Terra | 734 (68.53%) | 780 (72.83%) | 665 (62.09%) | 572 (53.41%) |
| Dense, original question and choices plus Terra cues | 707 (66.01%) | 782 (73.02%) | 654 (61.06%) | 579 (54.06%) |
| Dense, Terra cues alone, choices withheld from Terra | 700 (65.36%) | 759 (70.87%) | 630 (58.82%) | 560 (52.29%) |

### Comparison reported in Section 5.2

With choices withheld from Terra, the last row and the second row use the same cues. The gain in percentage points is 100 times the difference in correct answers divided by 1,071. The calculation uses the integer counts before rounding.

| Answer model | Net additional correct answers with dense retrieval | Gain (percentage points) |
| --- | ---: | ---: |
| Gemma 3 27B | +49 | +4.58 |
| Mistral Small 3.2 24B | +36 | +3.36 |
| Qwen3 8B | +41 | +3.83 |
| Saul 7B | +36 | +3.36 |

The gains span **3.36–4.58 percentage points** across the four answer models.
