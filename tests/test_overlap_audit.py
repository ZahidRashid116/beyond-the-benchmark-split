"""Synthetic check of the overlap audit: runs without any DementiaBank data."""
import numpy as np

from mmse_xcohort.overlap_audit import participant_audit, recording_audit, without_participants

VOCAB = ("boy girl cookie jar stool mother sink water dishes window curtains falling reaching "
         "kitchen plate overflowing standing taking drying looking outside garden tree path").split()


def fake_text(rng, n=60):
    return " ".join(rng.choice(VOCAB, n))


def make_data(seed=0):
    rng = np.random.default_rng(seed)
    n_src, n_bm, d = 40, 30, 64
    src_text = [fake_text(rng) for _ in range(n_src)]
    src_emb = rng.normal(size=(n_src, d))
    src_mmse = rng.integers(10, 31, n_src).astype(float)
    bm_text = [fake_text(rng) for _ in range(n_bm)]
    bm_emb = rng.normal(size=(n_bm, d))
    Q, _ = np.linalg.qr(src_emb.T)                    # benchmark-only speakers: unrelated to every source speaker
    bm_emb -= bm_emb @ Q @ Q.T
    bm_mmse = rng.integers(10, 31, n_bm).astype(float)
    dup = {3: 0, 7: 5, 12: 20}                       # source recording -> benchmark recording
    for s, b in dup.items():
        bm_text[b] = src_text[s]                      # same session, same transcript
        bm_emb[b] = src_emb[s] + 0.05 * rng.normal(size=d)   # re-processed audio
        bm_mmse[b] = src_mmse[s]
    split = np.array(["train"] * 20 + ["test"] * 10)
    return src_text, src_emb, src_mmse, bm_text, bm_emb, bm_mmse, split, dup


def test_recording_audit_finds_planted_duplicates():
    st, se, sm, bt, be, bm, split, dup = make_data()
    t, th = recording_audit([f"s{i}" for i in range(len(st))], st, se, sm,
                            [f"b{i}" for i in range(len(bt))], split, bt, be, bm)
    assert set(np.where(t.duplicate)[0]) == set(dup)
    assert t.loc[12, "duplicate_split"] == "test" and t.loc[3, "duplicate_split"] == "train"
    assert 0 < th["cosine_reference"] < 1


def test_participant_audit_and_subset():
    st, se, sm, bt, be, bm, split, dup = make_data(1)
    participant = np.array([f"p{i // 2}" for i in range(len(st))])      # two visits per participant
    M, found = participant_audit([f"b{i}" for i in range(len(bt))], split, bt, be,
                                 [f"v{i}" for i in range(len(st))], participant, st, se, tau_cos=0.9, jaccard_min=0.5,
                                 nn_min_cosine=0.5)   # random vectors: text and embedding can agree by chance
    assert set(M.loc[M.mapped, "participant"]) == {participant[s] for s in dup}
    keep = without_participants(participant, found)
    assert not keep[[3, 2, 7, 6, 12, 13]].any() and keep.sum() == len(st) - 6


def test_recording_audit_ignores_labels():
    st, se, sm, bt, be, bm, split, dup = make_data(2)
    ids_s, ids_b = [f"s{i}" for i in range(len(st))], [f"b{i}" for i in range(len(bt))]
    t1, _ = recording_audit(ids_s, st, se, sm, ids_b, split, bt, be, bm)
    rng = np.random.default_rng(5)
    t2, _ = recording_audit(ids_s, st, se, rng.permutation(sm), ids_b, split, bt, be, rng.permutation(bm))
    t3, _ = recording_audit(ids_s, st, se, None, ids_b, split, bt, be, None)
    assert (t1.duplicate == t2.duplicate).all() and (t1.duplicate == t3.duplicate).all()
    assert "mmse_equal_emb" in t1 and "mmse_equal_emb" not in t3
    assert (t1.loc[t1.duplicate, "shared_match"] == 1).all() and (t1.loc[~t1.duplicate, "shared_match"] == 0).all()


def test_same_participant_pairs_do_not_set_the_threshold():
    st, se, sm, bt, be, bm, split, dup = make_data(3)
    se = se.copy(); se[1] = se[0] + 0.01                  # two visits of one person, almost identical audio
    ids_s, ids_b = [f"s{i}" for i in range(len(st))], [f"b{i}" for i in range(len(bt))]
    _, th_naive = recording_audit(ids_s, st, se, sm, ids_b, split, bt, be, bm)
    part = [0, 0] + list(range(1, len(st) - 1))
    t, th = recording_audit(ids_s, st, se, sm, ids_b, split, bt, be, bm, src_participants=part)
    assert th_naive["cosine_reference"] > 0.99 and th["cosine_reference"] < th_naive["cosine_reference"]
    assert set(np.where(t.duplicate)[0]) == set(dup)


def test_fixed_threshold_and_participant_margins():
    st, se, sm, bt, be, bm, split, dup = make_data(4)
    t, th = recording_audit([f"s{i}" for i in range(len(st))], st, se, sm,
                            [f"b{i}" for i in range(len(bt))], split, bt, be, bm, cosine_threshold=0.9)
    assert th["cosine_reference"] == 0.9 and set(np.where(t.duplicate)[0]) == set(dup)
    participant = np.array([f"p{i // 2}" for i in range(len(st))])
    M, _ = participant_audit([f"b{i}" for i in range(len(bt))], split, bt, be,
                             [f"v{i}" for i in range(len(st))], participant, st, se,
                             tau_cos=0.9, jaccard_min=0.5, nn_min_cosine=0.5)
    assert {"cos_margin", "jac_margin", "visit_reused"} <= set(M.columns)
    assert (M.loc[M.mapped, "visit_reused"] == 1).all() and (M.loc[M.mapped, "cos_margin"] > 0).all()
