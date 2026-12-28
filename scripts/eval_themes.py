"""Score the Themes clustering against hand-labelled videos.

Usage: uv run python scripts/eval_themes.py [labels.tsv]

Reads the real Store and its stored vectors for the production model; embeds and fetches
nothing, so run the server first to bring the vectors up to date (opening the Store also
migrates it, as the server would). The labels file (default
~/.youtube_mcp/theme_labels.tsv: it holds Watch history, so it stays out of the repo) is
tab-separated with a header, one video per line: label, id, title, channel. The label is a
subject name, `-` for a video that belongs to no subject, or `?` for one too ambiguous to
score. Only label and id are read.

Subjects and groups are matched one to one, maximising the total F1: a group about two
subjects counts for one of them only. Precision counts labelled videos only: unlabelled
and `?` videos in a group are ignored.
"""

import sys
from pathlib import Path
from typing import NamedTuple

import numpy as np
from scipy.optimize import linear_sum_assignment

from youtube_mcp.local_embedder import MODEL
from youtube_mcp.store import Store, default_path
from youtube_mcp.taste import taste_signals
from youtube_mcp.themes import TOP_THEMES, theme_members

MIN_SUBJECT_VIDEOS = 5
"""Subjects with fewer labelled videos are listed but kept out of the averages."""


class Match(NamedTuple):
    precision: float
    recall: float
    f1: float
    rank: int
    """The matched group's place (1 = heaviest), or 0 when no group was matched."""


def match_subjects(subjects: dict[str, set[str]], groups: list[set[str]]) -> dict[str, Match]:
    """Match each subject to at most one group, and each group to at most one subject,
    maximising the total F1. `groups` hold labelled videos only, heaviest first."""
    names = list(subjects)
    scores = np.zeros((len(names), len(groups), 3))
    for s, name in enumerate(names):
        members = subjects[name]
        for g, group in enumerate(groups):
            hits = len(group & members)
            if hits:
                precision, recall = hits / len(group), hits / len(members)
                scores[s, g] = precision, recall, 2 * precision * recall / (precision + recall)
    found = dict.fromkeys(names, Match(0.0, 0.0, 0.0, 0))
    for s, g in zip(*linear_sum_assignment(scores[:, :, 2], maximize=True), strict=True):
        if scores[s, g, 2] > 0:
            precision, recall, f1 = scores[s, g]
            found[names[s]] = Match(float(precision), float(recall), float(f1), int(g) + 1)
    return found


def main() -> None:
    labels_path = (
        Path(sys.argv[1]) if len(sys.argv) > 1 else default_path().parent / "theme_labels.tsv"
    )
    label_of: dict[str, str] = {}
    for line in labels_path.read_text(encoding="utf-8").splitlines()[1:]:
        label, video_id = line.split("\t")[:2]
        if label != "?":
            label_of[video_id] = label

    store = Store(default_path())
    groups = theme_members(
        taste_signals(store.all_watched(), store.all_liked()), store.embeddings(MODEL)
    )
    counted = {i for g in groups for i in g}

    subjects: dict[str, set[str]] = {}
    for video_id, label in label_of.items():
        if label != "-":
            subjects.setdefault(label, set()).add(video_id)
    labelled = [{i for i in g if i in label_of} for g in groups]

    print(f"{len(groups)} groups, {len(counted)} videos in them; {len(label_of)} labelled")
    print(f"{'subject':<15}{'n':>4}{'prec':>6}{'rec':>6}{'f1':>6}{'rank':>6}{'split':>6}")
    rows: list[tuple[float, float, float]] = []
    matches = match_subjects(subjects, labelled)
    for name, members in sorted(subjects.items(), key=lambda s: -len(s[1])):
        # Groups holding at least 2 of the subject's videos: more than 1 means it is split.
        split = sum(len(g & members) >= 2 for g in labelled)
        precision, recall, f1, rank = matches[name]
        small = len(members) < MIN_SUBJECT_VIDEOS
        if not small:
            rows.append((precision, recall, f1))
        shown = f"{rank}{'' if rank <= TOP_THEMES else '*'}" if rank else "-"
        print(
            f"{name:<15}{len(members):>4}{precision:>6.2f}{recall:>6.2f}{f1:>6.2f}"
            f"{shown:>6}{split:>6}{'  (not averaged)' if small else ''}"
        )
    if rows:
        mean = [sum(r[k] for r in rows) / len(rows) for k in range(3)]
        print(f"{'MEAN':<15}{'':>4}{mean[0]:>6.2f}{mean[1]:>6.2f}{mean[2]:>6.2f}")
    none = {i for i, label in label_of.items() if label == "-"}
    in_group = sum(len(g & none) for g in labelled)
    print(f"`-` videos put in a group: {in_group} of {len(none)}")
    print(f"rank: the matched group's place by weight; * = outside the top {TOP_THEMES}")


if __name__ == "__main__":
    main()
