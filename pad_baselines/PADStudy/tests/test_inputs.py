from dataclasses import replace
import numpy as np
from PIL import Image
import pytest
from study.inputs import region,stretch,prepare,native_manifest
from study.runner import read,validate_frames
from vein_pad.data import read_manifest,write_manifest
from vein_pad.real7 import centroid_roi
from vein_pad.demo import make_demo

@pytest.fixture()
def data(tmp_path):
    return make_demo(tmp_path/"data")


def test_uint8_no_overflow():
    raw = np.tile(np.array([17,57,97,137,177],dtype=np.uint8),(20,6))
    result=stretch(raw)
    assert result.dtype==np.uint8
    assert result[0,:5].tolist()==[0,64,128,191,255]
    assert raw[0,0]==17 and raw.max()==177


def test_saturated_range_is_identity():
    raw=np.arange(1024,dtype=np.uint8).reshape(32,32)
    assert np.array_equal(stretch(raw),raw)


@pytest.mark.parametrize("size",[2,22,25.5,91])
def test_bad_square(size):
    with pytest.raises(ValueError):
        region(np.arange(80*80,dtype=np.uint8).reshape(80,80),size=size)


def test_centroid_equals_original_real7():
    a=np.random.default_rng(42).integers(0,256,(480,640),dtype=np.uint8)
    raw, box, padded=region(a,size=381)
    assert not padded
    assert box[2:]==(381,381)
    np.testing.assert_array_equal(stretch(raw),centroid_roi(a))


def test_padding_at_edge_is_identical():
    a=np.zeros((80,90),np.uint8)
    a[0,0]=255
    a[1,2]=120
    raw,box,padded=region(a,size=41)
    assert padded and box[0]<0 and box[1]<0
    assert raw[0,0]==255
    np.testing.assert_array_equal(stretch(raw),centroid_roi(a,41))


@pytest.mark.parametrize("box",[(5,2,96,60),(2,5,21,30),(1,3,23,14),(-1,15,32,32),(0,0,96,96)])
def test_bad_coordinates(box):
    with pytest.raises(ValueError):
        region(np.arange(96*96,dtype=np.uint8).reshape(96,96),box=box)


def test_raw_and_normalized_geometry(tmp_path,data):
    r,n=prepare(data,tmp_path/"inputs")
    raw,norm=read_manifest(r),read_manifest(n)
    assert len(raw)==len(norm)==96
    for a,b in zip(raw,norm):
        assert a.full==b.full and a.presentation==b.presentation
        full,roi=(x for _,x in a.frames(("full","cropped")))
        np.testing.assert_array_equal(full[8:88,24:104],roi)
        np.testing.assert_array_equal(stretch(roi),next(b.frames(("cropped",)))[1])
    with pytest.raises(FileExistsError):
        prepare(data,tmp_path/"inputs")


def test_refuse_pre_normalized(tmp_path,data):
    _,n=prepare(data,tmp_path/"first")
    with pytest.raises(ValueError,match="cropped"):
        prepare(n,tmp_path/"second")


def test_duplicate_after_normalization(data,tmp_path):
    paths=read_manifest(data)
    for i,base in enumerate((16,56)):
        frame=np.full((96,128),2+i,dtype=np.uint8)
        frame[8:88,24:104]=base+np.arange(80,dtype=np.uint8)
        Image.fromarray(frame).save(paths[i].full)
    with pytest.raises(ValueError,match="дубликат"):
        prepare(data,tmp_path/"inputs")


def test_refuse_real7_mislabelling(data):
    with pytest.raises(ValueError,match="print"):
        native_manifest(read_manifest(data),data.parent/"export.csv")


def test_export_by_attempt(data):
    samples=[replace(s,attack_type={"pattern_b":"print","unseen_c":"display",
                     "pattern_a":"display","":""}[s.attack_type]) for s in read_manifest(data)]
    out=data.parent/"export.csv"
    rows=native_manifest(samples[::-1],out)
    assert len(rows)==48 and all(r["image_path"].endswith("f0.png") for r in rows)
    assert {r["attack_type"] for r in rows}=={"none","print","display"}
    assert {r["split"] for r in rows}=={"train","val","test"}
    assert all(r["sample_id"].startswith(r["group_id"]) for r in rows)


def test_split_leak_rejected(data):
    records=read(data)
    records[-1]["subject"]=records[0]["subject"]
    out=data.parent/"bad.csv"
    write_manifest(out,[list(r.values()) for r in records])
    with pytest.raises(ValueError,match="выборки"):
        read_manifest(out)


def test_scores_never_reordered(data):
    samples=read_manifest(data)
    table=[dict(sample_id=s.sample_id,subject=s.subject,presentation=s.presentation,split=s.split,
                bona_fide=str(s.label),attack_type=s.attack_type,score="0.5") for s in samples]
    with pytest.raises(ValueError):
        validate_frames(samples,table[::-1])
    table[0]["score"]="nan"
    with pytest.raises(ValueError):
        validate_frames(samples,table)
