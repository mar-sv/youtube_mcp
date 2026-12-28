"""The Themes eval script's scoring: each group counts for at most one subject."""

import pytest

from scripts.eval_themes import match_subjects


def test_a_group_holding_two_subjects_is_credited_to_one_only():
    subjects = {"running": {"r1", "r2", "r3"}, "baking": {"b1", "b2"}}
    groups = [{"r1", "r2", "r3", "b1", "b2"}]

    found = match_subjects(subjects, groups)

    assert found["running"].rank == 1
    assert found["running"].f1 == pytest.approx(0.75)  # precision 3/5, recall 1
    assert found["baking"].rank == 0  # not found
    assert found["baking"].f1 == 0.0


def test_subjects_are_matched_to_maximise_the_total_f1():
    # Greedy (best subject first) would give group 1 to running and leave baking a worse one.
    subjects = {"running": {"r1", "r2", "r3", "r4"}, "baking": {"b1", "b2"}}
    # running: group 1 F1 0.67, group 2 F1 0.4. baking: group 1 F1 0.57.
    groups = [{"r1", "r2", "r3", "b1", "b2"}, {"r4"}]

    found = match_subjects(subjects, groups)

    assert (found["running"].rank, found["baking"].rank) == (2, 1)
