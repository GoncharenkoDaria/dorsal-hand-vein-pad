"""Nguyen (2013), using D. Goncharenko's notebook parameter grid.

A frame gets a score. Hyperparameters and thresholds are chosen on mean
presentation scores on dev. Never deserialize a notebook or a pickled model.
"""
from itertools import product
from time import perf_counter
import numpy as np
from PIL import Image
import pywt
from sklearn.metrics import roc_curve
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import SVC
from vein_pad.data import by_presentation
from vein_pad.features import check_frame

RADII = (12, 24, 36, 48, 56)
COLUMNS = tuple(f"fft_r{r}" for r in RADII)+("haar","daubechies_db2","daubechies_db4")


def features(frame):
    image = Image.fromarray((check_frame(frame).astype(np.float64)/255).astype(np.float32))
    def resized(side):
        return np.asarray(image.resize((side,side), Image.Resampling.BILINEAR), dtype=np.float64)
    def score(pixels, wavelet, level):
        hh = pywt.wavedec2(pixels, wavelet, mode="symmetric", level=level)[1][2]
        return 1-float(np.std(hh))
    power = np.abs(np.fft.fftshift(np.fft.fft2(resized(128))))**2
    y,x = np.ogrid[-64:64, -64:64]
    dist = x*x + y*y
    result = []
    for r in RADII:
        low = dist <= r*r
        result.append(float(power[~low].sum()/power[low].sum()))
    db = resized(32)
    result.extend([score(resized(64),"haar",2),score(db,"db2",1),score(db,"db4",1)])
    return np.array(result)


def extract(frames):
    x, times = [], []
    for frame in frames:
        start = perf_counter()
        x.append(features(frame))
        times.append(1000*(perf_counter()-start))
    return np.stack(x), float(np.median(times))


def selection_eer(target, scores):
    """Match the notebook's ROC ordering, including ties."""
    if set(target) != {0,1} or not np.isfinite(scores).all():
        raise ValueError("Для выбора модели нужны оба класса и конечные оценки")
    fa, tpr, _ = roc_curve(target, scores, pos_label=1, drop_intermediate=False)
    diff = fa - (1-tpr)
    k = int(np.searchsorted(diff,0.0))
    if diff[k] == 0:
        return float(fa[k])
    fraction = -diff[k-1]/(diff[k]-diff[k-1])
    return float(fa[k-1]+fraction*(fa[k]-fa[k-1]))


def fit(train_x, train_labels, dev_x, dev_rows):
    """No interface for test labels. All 48 SVM variants use training data only."""
    def loss(scores):
        people, z = by_presentation(dev_rows, scores)
        return selection_eer([s.label for s in people],z)
    errors = [loss(col) for col in dev_x.T]
    indices = [int(np.argmin(errors[:5])),5,6+int(np.argmin(errors[6:]))]
    scaler = MinMaxScaler().fit(train_x[:,indices])
    x = scaler.transform(train_x[:,indices])
    val = scaler.transform(dev_x[:,indices])
    best, error, search = None, float("inf"), []
    for c,degree,gamma,coef0 in product((0.1,1,10,100),(2,3),("scale",0.1,1.),(0.,1.)):
        params = dict(C=c, degree=degree, gamma=gamma, coef0=coef0)
        candidate = SVC(kernel="poly",**params).fit(x, train_labels)
        e = loss(candidate.decision_function(val))
        search.append(dict(**params, dev_eer=e))
        if e < error:
            best, error, selected = candidate, e, params
    audit = dict(columns=[COLUMNS[j] for j in indices], parameters=selected, dev_eer=error,
                 single_dev_eer=dict(zip(COLUMNS, errors)), grid=search)
    params = dict(indices=np.array(indices), scale=scaler.scale_, offset=scaler.min_,
                  sv=best.support_vectors_, coef=best.dual_coef_[0],
                  intercept=best.intercept_[0], degree=best.degree,
                  gamma=best._gamma, coef0=best.coef0)
    np.testing.assert_allclose(predict(params, dev_x),best.decision_function(val),atol=1e-8,rtol=1e-8)
    return params, audit


def predict(params, x):
    """Evaluate the polynomial kernel in batches using numeric arrays only."""
    z = x[:,params["indices"]]*params["scale"] + params["offset"]
    values = []
    for batch in np.array_split(z,1+(len(z)-1)//256):
        gram = (batch @ params["sv"].T)*params["gamma"] + params["coef0"]
        values.append((gram**int(params["degree"])) @ params["coef"] + params["intercept"])
    scores = np.concatenate(values)
    if not np.isfinite(scores).all():
        raise ValueError("Неконечные оценки Nguyen")
    return scores
