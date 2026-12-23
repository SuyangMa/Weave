from lxml import etree

from .base import Query
from .dom import get_target_obs
from .mind2web_candidates import candidates, fit_ranker, rank_pages


VALIDATION_FOLDS = 5


def candidate_pages(sample, table):
    pages = []
    for step in sample["actions"]:
        key = f"{sample['annotation_id']}_{step['action_uid']}"
        tree = etree.fromstring(step["cleaned_html"])
        pages.append(candidates(tree, step["raw_html"], table["ranks"][key], table["scores"][key]))
    return pages


def fit_validation_rankers(training, *, test):
    if test:
        return [fit_ranker(training)]
    return [
        fit_ranker(row for i, row in enumerate(training) if i % VALIDATION_FOLDS != fold)
        for fold in range(VALIDATION_FOLDS)
    ]


def prepare_query(task, html_pages, pages, ranker):
    choices = tuple(rank_pages(ranker, task, pages))
    observations, history = [], []
    for html, ids in zip(html_pages, choices, strict=True):
        tree = etree.fromstring(html)
        observations.append(get_target_obs(tree, ids))
        history.append(get_target_obs(tree, ids[:3]))
    return Query(task, tuple(observations), history_observations=tuple(history), candidates=choices)
