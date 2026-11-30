"""Recompute the eight-condition MBE table from the released correctness indicators."""
import json
from pathlib import Path

import numpy as np


MODELS = {
    "gemma": "Gemma 3 27B",
    "mistral": "Mistral Small 3.2 24B",
    "qwen": "Qwen3 8B",
    "saul": "Saul 7B",
}
CONDITIONS = {
    "graph_full": "Graph, choices visible to Terra",
    "graph_masked": "Graph, choices withheld from Terra",
    "raw_same_cues": "Raw passage scoring, Terra cues from visible choices",
    "dense_full": "Unexpanded dense, choices visible to retriever",
    "dense_masked": "Unexpanded dense, choices withheld from retriever",
    "dense_cues_only": "Dense, Terra cues alone, choices visible to Terra",
    "dense_expanded": "Dense, original question and choices plus Terra cues",
    "dense_masked_cues_only": "Dense, Terra cues alone, choices withheld from Terra",
}


def accuracy_table(counts, n):
    """Return the reviewer-facing table and the four exact paired count differences."""
    lines = [
        "# MBE retrieval controls at initial depth ten",
        "",
        "Each cell gives the number of correct answers out of 1,071 and ordinary answer accuracy. "
        "Every answerer received the available facts, question stem and choices, with up to ten original passages "
        "from the initial ranking. Unparseable answers count as incorrect.",
        "",
        "Terra generated the weighted search cues. The graph scored those cues against fields in the "
        "Qwen-extracted graph. Raw passage scoring applied the cues to the original text. The dense retriever "
        "was Qwen3 Embedding 8B. When choices were withheld from Terra, the writer received only the available "
        "facts and question stem. Its two unrecoverable queries supplied empty evidence in both matched conditions.",
        "",
        "| Retrieval condition | " + " | ".join(MODELS.values()) + " |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for condition, label in CONDITIONS.items():
        cells = [f"{count} ({100 * count / n:.2f}%)" for count in counts[condition]]
        lines.append("| " + " | ".join([label, *cells]) + " |")

    gains = counts["dense_masked_cues_only"] - counts["graph_masked"]
    lines += [
        "",
        "### Comparison reported in Section 5.2",
        "",
        "With choices withheld from Terra, the last row and the second row use the same cues. "
        "The gain in percentage points is 100 times the difference in correct answers divided by 1,071. "
        "The calculation uses the integer counts before rounding.",
        "",
        "| Answer model | Net additional correct answers with dense retrieval | Gain (percentage points) |",
        "| --- | ---: | ---: |",
    ]
    for name, gain in zip(MODELS.values(), gains, strict=True):
        lines.append(f"| {name} | {gain:+d} | {100 * gain / n:+.2f} |")
    lines += ["", f"The gains span **{100 * min(gains) / n:.2f}–{100 * max(gains) / n:.2f} percentage points** across the four answer models."]
    return "\n".join(lines) + "\n", gains


def verify(folder):
    with np.load(folder / "correctness.npz", allow_pickle=False) as data:
        assert set(data.files) == {"question_ids", "conditions", "models", "correct"}
        assert data["conditions"].tolist() == list(CONDITIONS)
        assert data["models"].tolist() == list(MODELS)
        with np.load(folder.parent / "statistics/validated_inputs.npz", allow_pickle=False) as study:
            assert np.array_equal(data["question_ids"], study["mbe_ids"])
        flags = data["correct"]
        assert flags.shape == (1071, 8, 4) and flags.dtype == np.bool_
        counts = dict(zip(CONDITIONS, flags.sum(axis=0), strict=True))
    table, gains = accuracy_table(counts, len(flags))
    assert (folder / "table.md").read_text(encoding="utf-8") == table, "The table differs from the saved answers"
    return {"status": "PASS", "questions": len(flags), "accuracy_cells": len(CONDITIONS) * len(MODELS),
            "scored_answers": flags.size, "net_correct_dense_minus_graph": dict(zip(MODELS, map(int, gains))),
            "range_pp": [round(100 * int(value) / len(flags), 2) for value in (min(gains), max(gains))]}


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled.")
    print(json.dumps(verify(Path(__file__).resolve().parent)))
