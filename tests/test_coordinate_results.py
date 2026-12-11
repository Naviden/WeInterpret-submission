"""Numerical and sample-identity regression checks for the manuscript release."""
import numpy as np

from coordinate_specificity.reproduce import draws, interval, outputs, point, table_rows
from coordinate_specificity.replay import validate

def test_published_rows_from_measurements():
    rows=[*table_rows("3"),*table_rows("11")]
    expected=[
        (.5051,.4964,.0087,-.0554,.0768,33,85),
        (.5162,.5109,.0053,-.0729,.0969,32,81),
        (.5236,.5049,.0187,-.0394,.0825,38,84),
        (.5000,.5014,-.0013,-.0150,.0071,128,1029),
        (.4966,.4825,.0141,-.0410,.0886,29,64),
        (.5009,.4996,.0013,-.0049,.0073,128,1116),
    ]
    for r,e in zip(rows,expected,strict=True):
        assert [round(x,4) for x in [r["assigned_auc"],r["matched_auc"],r["difference"],*r["interval"]]]==list(e[:5])
        assert (r["evaluable_coordinates"],r["evaluable_coordinate_frames"])==e[5:]

def test_paired_contrasts_and_sample_integrity():
    expected=[(.0061,-.0529,.0672,70),(.0078,-.0607,.0817,68),(-.0096,-.0835,.0708,72),(.0031,-.0616,.0783,59)]
    for r,e in zip(outputs()["paired"],expected,strict=True):
        assert [round(x,4) for x in [r["difference_of_gaps"],*r["interval"]]]==list(e[:3])
        assert r["common_coordinate_frames"]==e[3]
    assert validate()==dict(unique_evaluation_words=3918,discovery_overlap=0,
        coordinate_frame_method_slots=7680,evaluable_slots=2459,matched_panels=321)

def test_missingness_and_equal_frame_weight():
    v=np.array([[.2,np.nan,np.nan],[0,.8,.7]])
    assert np.isclose(point(v),.35) and not np.isclose(point(v),np.nanmean(v))
    f,a=draws(2,3,200);axis_only=np.array([[.7,np.nan,np.nan],[.8,np.nan,np.nan]])
    assert interval(axis_only,f,a,.95) is None
