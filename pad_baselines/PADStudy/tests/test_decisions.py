import numpy as np
import pytest
import shutil
from study import ROOT,STAGES,METHODS
from study.runner import group_scores, read
from study.results import verify,audit_decisions,summarize
from study.nguyen import features,fit,predict,selection_eer
from vein_pad.data import read_manifest,by_presentation
from vein_pad.demo import make_demo
from vein_pad.metrics import eer


def test_haar_and_db_consistency():
    x=np.arange(96*128,dtype=np.uint8).reshape(96,128)
    z=features(x)
    assert z.shape==(8,) and np.all(np.isfinite(z))
    assert np.all(np.diff(z[:5])<=0)


def test_unequal_frame_counts(tmp_path):
    s=read_manifest(make_demo(tmp_path/"files"))
    a,b=s[0],s[2]
    attempts,z=by_presentation([a,b,a,a],[0.2,0.7,0.5,0.8])
    assert len(attempts)==2
    np.testing.assert_allclose(z,[0.5,0.7])


@pytest.mark.parametrize("values",[[1,1,1,1],[0.2,0.3,0.4,0.5],[1,1,0,0],[1,0,1,0]])
def test_tied_roc(values):
    y=[0,0,1,1]
    assert np.isclose(selection_eer(y,values),eer(y,values))


def test_threshold_does_not_depend_on_test(tmp_path):
    samples=read_manifest(make_demo(tmp_path/"files"))
    scores=np.arange(len(samples),dtype=float)
    before=group_scores(samples,scores)[2]
    scores[[s.split=="test" for s in samples]]=1e6
    assert group_scores(samples,scores)[2]==before


def test_param_grid_and_numeric_model(tmp_path):
    rows=read_manifest(make_demo(tmp_path/"imgs"))
    tr=[s for s in rows if s.split=="train"]
    val=[s for s in rows if s.split=="dev"]
    x=np.random.default_rng(42).normal(size=(len(tr)+len(val),8))
    model,audit=fit(x[:len(tr)],[s.label for s in tr],x[len(tr):],val)
    assert len(audit["grid"])==48 and audit["columns"][1]=="haar"
    np.savez(tmp_path/"detector.npz",**model)
    with np.load(tmp_path/"detector.npz",allow_pickle=False) as readback:
        np.testing.assert_allclose(predict(model,x),predict(readback,x))


def test_recount_reference(tmp_path):
    info=verify(ROOT/"evidence")
    assert info["synthetic"] and info["unseen"]==["unseen_c"]
    decisions=read(ROOT/"evidence"/"decisions.csv")
    metrics,attacks,paired=summarize(decisions,info["known"])
    assert len(metrics)==len(METHODS)*len(STAGES)==45
    assert len(attacks)==90 and len(paired)==90
    assert all(p["both_correct"]+p["both_wrong"]+p["fixed"]+p["new_errors"]==p["n"] for p in paired)
    assert all(p["blocked"]+p["missed"]==6 and p["accepted_genuine"]+p["rejected"]==6 for p in metrics)
    assert all((p["attack_type"]=="unseen_c")==bool(p["unseen"]) for p in attacks)


@pytest.mark.parametrize("field,value",[
    ("presentation","different"),("threshold","5000"),("subject","p666"),
    ("accepted","2"),("score","NaN"),("item","10"),("stage","wrong"),("split","train")])
def test_corrupt_rows_are_rejected(field,value):
    decisions=read(ROOT/"evidence"/"decisions.csv")
    decisions[0][field]=value
    with pytest.raises(ValueError):
        audit_decisions(decisions)


def test_missing_pair_or_duplicate():
    rows=read(ROOT/"evidence"/"decisions.csv")
    with pytest.raises(ValueError):
        audit_decisions(rows[1:])
    with pytest.raises(ValueError):
        audit_decisions(rows+[rows[0]])


def test_fixed_threshold_and_recalibration():
    rows=read(ROOT/"evidence"/"decisions.csv")
    groups=audit_decisions(rows)
    for i in METHODS:
        for p,row in groups["frozen",i].items():
            assert row["threshold"]==groups["raw",i][p]["threshold"]
            assert row["score"]==groups["recalibrated",i][p]["score"]


def test_corrupt_saved_table(tmp_path):
    folder=tmp_path/"test"
    shutil.copytree(ROOT/"evidence",folder)
    with (folder/"comparison.csv").open("a") as f:
        f.write("changed")
    with pytest.raises(ValueError,match="контрольные"):
        verify(folder)
