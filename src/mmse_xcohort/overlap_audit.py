"""Content-based overlap audit between a benchmark (e.g. ADReSSo) and its source corpus (e.g. Pitt).

Benchmarks built from DementiaBank often rename files, so shared recordings cannot be found by ID.
This module matches them by content, as in Section III-C of the paper:

1. ``recording_audit``: each source recording (e.g. a Pitt baseline visit) against every benchmark
   recording, using transcript word-trigram Jaccard and the cosine of standardized HuBERT embeddings.
   The cosine threshold comes from the data: the most similar pair of recordings from *different*
   source participants. No label (MMSE, diagnosis) enters either rule.
2. ``participant_audit``: each benchmark recording against *every* visit of the source corpus, so that
   participants who appear through another visit are found as well.

What it finds is detected overlap. Recordings it cannot match are not guaranteed to be independent.
No data ship with this module; run it on your own copies of the corpora.
"""
import re

import numpy as np
import pandas as pd


def words(text):
    return re.findall(r"[a-z']+", (text or "").lower())


def trigrams(w):
    return {tuple(w[i:i + 3]) for i in range(len(w) - 2)}


def jaccard_matrix(texts_a, texts_b):
    """Word-trigram Jaccard between every text in ``texts_a`` and every text in ``texts_b``."""
    A = [trigrams(words(t)) for t in texts_a]
    B = [trigrams(words(t)) for t in texts_b]
    return np.array([[len(a & b) / max(len(a | b), 1) for b in B] for a in A])


def unit_rows(X):
    X = np.asarray(X, float)
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)


def standardize(X, ref):
    """Standardize with the mean and SD of ``ref`` (in the paper: the ADReSSo training embeddings)."""
    mu, sd = ref.mean(0), ref.std(0)
    return (X - mu) / np.where(sd > 0, sd, 1.0)


def recording_audit(src_ids, src_texts, src_emb, src_mmse, bm_ids, bm_split, bm_texts, bm_emb, bm_mmse,
                    jaccard_strong=0.5, src_participants=None, cosine_threshold=None, borderline_margin=0.03):
    """Find source recordings that also appear in the benchmark (Eq. 3 of the paper).

    A source recording p is a duplicate when

        max_a J(p, a) >= ``jaccard_strong``   or   c(p, a*) > tau_c,

    where J is the word-trigram Jaccard, c the cosine of standardized embeddings, a* the benchmark
    recording with the highest cosine, and tau_c the largest cosine between recordings of two *different*
    source participants (or ``cosine_threshold`` if given). The rule uses no labels. ``src_mmse`` and
    ``bm_mmse`` may be None; when given, MMSE agreement with each match is reported in the table as a
    check only.

    ``src_participants`` (optional) gives the participant of each source recording. Pairs from the same
    participant are then left out of the reference, so tau_c is the largest cosine between different
    people even when the source contains several visits per person. Without it every pair of source
    recordings is treated as coming from different people, which suits one recording per participant.

    Recordings that are not duplicates but come within ``borderline_margin`` of tau_c, or whose Jaccard
    exceeds the different-participant reference, are flagged ``borderline`` for sensitivity analyses.
    Embeddings should already be standardized the same way for both corpora (see ``standardize``).
    Returns (table, thresholds).
    """
    src_ids, bm_ids, bm_split = list(src_ids), list(bm_ids), np.asarray(bm_split)
    J = jaccard_matrix(src_texts, bm_texts)
    Jss = jaccard_matrix(src_texts, src_texts)
    Hs, Hb = unit_rows(src_emb), unit_rows(bm_emb)
    C, Css = Hs @ Hb.T, Hs @ Hs.T
    same = np.eye(len(src_ids), dtype=bool)
    if src_participants is not None:
        sp = np.asarray(src_participants)
        same = sp[:, None] == sp[None, :]
    Jss[same], Css[same] = -1, -1
    th_j = float(Jss.max())
    th_c = float(Css.max()) if cosine_threshold is None else float(cosine_threshold)

    jb, cb = J.argmax(1), C.argmax(1)
    t = pd.DataFrame(dict(src_id=src_ids,
                          text_match=np.array(bm_ids)[jb], text_split=bm_split[jb], jaccard=J.max(1),
                          emb_match=np.array(bm_ids)[cb], emb_split=bm_split[cb], cosine=C.max(1),
                          same_match=jb == cb))
    by_text = t.jaccard >= jaccard_strong
    by_emb = ~by_text & (t.cosine > th_c)
    t["duplicate"] = by_text | by_emb
    t["duplicate_split"] = np.where(by_text, t.text_split, np.where(by_emb, t.emb_split, ""))
    t["borderline"] = ~t.duplicate & ((t.cosine > th_c - borderline_margin) | (t.jaccard > th_j))
    # how many source recordings point to the same benchmark recording (more than one is suspicious)
    match = pd.Series(np.where(by_text, t.text_match, np.where(by_emb, t.emb_match, None)))
    t["shared_match"] = match.map(match.value_counts()).fillna(0).astype(int).values
    if src_mmse is not None and bm_mmse is not None:       # label agreement: reported, never used by the rule
        src_mmse, bm_mmse = np.asarray(src_mmse, float), np.asarray(bm_mmse, float)
        t["mmse_equal_text"] = src_mmse == bm_mmse[jb]
        t["mmse_equal_emb"] = src_mmse == bm_mmse[cb]
    return t, dict(jaccard_reference=th_j, cosine_reference=th_c, jaccard_strong=jaccard_strong)


def participant_audit(bm_ids, bm_split, bm_texts, bm_emb, visit_keys, visit_participant, visit_texts, visit_emb,
                      tau_cos=0.898, jaccard_min=0.2, nn_min_cosine=None):
    """Map every benchmark recording to its closest source visit, over all visits of every participant.

    A benchmark recording is mapped when the embedding cosine to its closest visit exceeds ``tau_cos``
    (the paper uses the largest cosine between different Pitt participants, 0.898), or the transcript
    Jaccard to its closest visit is at least ``jaccard_min``, or text and embedding point to the same visit.
    The rule uses no labels, so MMSE can be used afterwards to check it. Standardize both sets of embeddings
    the same way first (see ``standardize``).

    The last condition can accept weak matches. ``nn_min_cosine`` (default None, as in the paper) requires
    a minimum cosine for it. The table also reports how clear each match is: ``cos_margin`` and
    ``jac_margin`` are the gaps between the best and second-best visit, and ``visit_reused`` counts the
    benchmark recordings mapped to the same visit. Small margins and reused visits are the matches to
    treat with most caution.

    Returns the mapping table and the sets of source participants found in each benchmark split.
    """
    bm_split = np.asarray(bm_split)
    keys, part = np.asarray(visit_keys), np.asarray(visit_participant)
    C = unit_rows(bm_emb) @ unit_rows(visit_emb).T
    J = jaccard_matrix(bm_texts, visit_texts)
    cb, cv = C.argmax(1), C.max(1)
    jb, jv = J.argmax(1), J.max(1)
    nn = cb == jb
    if nn_min_cosine is not None:
        nn &= cv >= nn_min_cosine
    ok = (cv > tau_cos) | (jv >= jaccard_min) | nn
    idx = np.where(cv > tau_cos, cb, jb)
    rule = np.select([cv > tau_cos, jv >= 0.5, jv >= jaccard_min, nn],
                     ["embedding", "jaccard>=0.5", f"jaccard {jaccard_min}-0.5", "text=embedding visit"], "none")
    second = lambda X: np.sort(X, 1)[:, -2] if X.shape[1] > 1 else np.full(len(X), np.nan)
    M = pd.DataFrame(dict(bm_id=list(bm_ids), split=bm_split, mapped=ok, visit=keys[idx], participant=part[idx],
                          cosine=cv, jaccard=jv, rule=rule, cos_margin=cv - second(C), jac_margin=jv - second(J)))
    M["visit_reused"] = M.groupby("visit")["mapped"].transform("sum").where(M.mapped, 0).astype(int)
    found = {s: set(M.loc[M.mapped & (M.split == s), "participant"]) for s in np.unique(bm_split)}
    return M, found


def without_participants(participants, found):
    """Boolean mask over ``participants``: True for those not found in any benchmark split."""
    seen = set().union(*found.values()) if found else set()
    return ~np.isin(np.asarray(participants), list(seen))
