"""Verify the original pair first, then disjoint chunks of lower-ranked actions."""
from time import perf_counter

from scripts.evaluate_replay_budget import small_search


def search_ranked(scene, belief, ranking, select, details, chunk=1):
    if not 0 <= chunk <= 7 or not 1 <= len(ranking) <= 9 or len(set(ranking)) != len(ranking):
        raise ValueError('Invalid fallback width or ranking')
    start = perf_counter()
    choices, checked = small_search(scene, belief, ranking[:2], 2, select_verified=select)
    split = perf_counter()
    details.update(pair_edges=checked, pair_ms=1000 * (split-start))
    if choices or not chunk or len(ranking) <= 2:
        return choices, checked

    # Preserve single-candidate geometry even when checking the tail in batches.
    def first(geometry):
        move = next(iter(geometry))
        return select({move: geometry[move]})

    tested = details['fallback'] = []
    for i in range(2, len(ranking), chunk):
        group = ranking[i:i+chunk]
        tested.extend(group)
        choices, count = small_search(scene, belief, group, 2, select_verified=first)
        checked += count
        if choices:
            break
    details['extra_ms'] = 1000 * (perf_counter()-split)
    return choices, checked
