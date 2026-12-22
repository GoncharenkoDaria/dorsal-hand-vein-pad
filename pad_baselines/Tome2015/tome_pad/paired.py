"""Matched changes between full and cropped decisions, grouped by presentation."""

from __future__ import annotations


def paired_counts(method, full, cropped):
    """Each mapping contains presentation ID -> (person, ground truth, decision)."""
    if not full or full.keys() != cropped.keys():
        raise ValueError("Для сравнения нужны одни и те же предъявления")
    groups = {0: [], 1: []}
    for key, (person, label, a) in full.items():
        person2, label2, b = cropped[key]
        if (person, label) != (person2, label2) or not {a, b, label} <= {0, 1}:
            raise ValueError("Метки двух режимов не согласованы")
        groups[label].append((person, int(a != label), int(b != label)))
    rows = []
    for label, items in groups.items():
        if not items:
            raise ValueError("Нужны оба класса")
        worse = sum(b > a for _, a, b in items)
        better = sum(a > b for _, a, b in items)
        both = sum(a == b == 1 for _, a, b in items)
        rows.append(
            {
                "method": method,
                "label": "bona_fide" if label else "attack",
                "presentations": len(items),
                "subjects": len({p for p, _, _ in items}),
                "wrong_full_only": better,
                "wrong_cropped_only": worse,
                "wrong_both": both,
                "correct_both": len(items) - worse - better - both,
                "subjects_with_changes": len({p for p, a, b in items if a != b}),
                "error_delta_pp": 100 * (worse - better) / len(items),
            }
        )
    return rows
