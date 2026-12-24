"""Checks that the portal gives farmers correct answers.

Runs the real app and models, so it needs the packages in requirements.txt
plus pytest. Run from the project root: python -m pytest tests
"""
import io
import os
import re
import sys

import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIXTURES = os.path.join(ROOT, 'tests', 'fixtures')
os.chdir(ROOT)  # app.py loads its models and data by relative path
sys.path.insert(0, ROOT)

import app as portal  # noqa: E402

ARMYWORM, MITES = 1, 6  # class numbers used by app.predict()


@pytest.fixture
def client():
    return portal.app.test_client()


# --- Pest photos ---------------------------------------------------------

@pytest.mark.parametrize('photo, expected', [
    ('mite.jpg', MITES),
    ('armyworm.jpg', ARMYWORM),
])
def test_pest_photo_is_identified(photo, expected):
    assert portal.pred_pest(os.path.join(FIXTURES, photo)) == expected


def test_file_that_is_not_an_image_is_rejected(client):
    name = 'test-not-an-image.jpg'
    try:
        page = client.post('/predict', data={
            'image': (io.BytesIO(b'not an image'), name)})
        assert 'Kindly upload image file' in page.get_data(as_text=True)
    finally:
        os.remove(os.path.join('static', 'user uploaded', name))


# --- Crop prediction -----------------------------------------------------

def test_typical_conditions_for_each_crop_predict_that_crop(client):
    typical = pd.read_csv('Data/crop_recommendation.csv').groupby('label').median()
    wrong = {}
    for crop, row in typical.iterrows():
        page = client.post('/crop_prediction', data={
            'nitrogen': int(row.N), 'phosphorous': int(row.P),
            'potassium': int(row.K), 'ph': row.ph, 'rainfall': row.rainfall,
            'temperature': row.temperature, 'humidity': row.humidity,
        }).get_data(as_text=True)
        answer = re.search(r'<i>\s*(\w+)\s*</i>', page).group(1)
        if answer != crop:
            wrong[crop] = answer
    assert wrong == {}


# --- Nitrogen advice -----------------------------------------------------

def nitrogen_advice(client, nitrogen):
    """Advice for growing rice, which needs N=120, P=60, K=60."""
    page = client.post('/fertilizer-predict', data={
        'cropname': 'rice', 'nitrogen': nitrogen,
        'phosphorous': 60, 'potassium': 60}).get_data(as_text=True)
    return page.split("farm's N value")[1].split("farm's P value")[0].lower()


ADDS_NITROGEN = ['adding manure', 'coffee grinds', 'nitrogen fixing',
                 'npk fertilizers with high n']
REMOVES_NITROGEN = ['sawdust', 'heavy nitrogen feeding', 'leach', 'sugar',
                    'do nothing']


@pytest.mark.parametrize('nitrogen, level, wanted, unwanted', [
    (0, 'is low', ADDS_NITROGEN, REMOVES_NITROGEN),
    (300, 'is high', REMOVES_NITROGEN, ADDS_NITROGEN),
])
def test_nitrogen_advice_matches_soil(client, nitrogen, level, wanted, unwanted):
    advice = nitrogen_advice(client, nitrogen)
    assert level in advice
    assert [tip for tip in wanted if tip not in advice] == []
    assert [tip for tip in unwanted if tip in advice] == []


# --- Crop form limits ----------------------------------------------------

@pytest.mark.parametrize('field, column', [
    ('nitrogen', 'N'), ('phosphorous', 'P'), ('potassium', 'K'),
    ('ph', 'ph'), ('temperature', 'temperature'), ('humidity', 'humidity'),
])
def test_crop_form_accepts_every_value_in_training_data(client, field, column):
    page = client.get('/CropRecommendation.html').get_data(as_text=True)
    tag = next(t for t in re.findall(r'<input[^>]*>', page)
               if 'name="%s"' % field in t)
    low, high = (float(re.search(r'\b%s\s*=\s*"([\d.]+)"' % a, tag).group(1))
                 for a in ('min', 'max'))
    values = pd.read_csv('Data/crop_recommendation.csv')[column]
    assert low <= values.min()
    assert values.max() <= high


# --- Pesticide doses -----------------------------------------------------
# tbsp rates: Philippine FPA registered products list, 30 Sep 2026.
# per-hectare rates: TNAU approved uses of registered insecticides (India).

@pytest.mark.parametrize('pest, product, dose', [
    ('mites', 'biostadt-malathion-57-ec', '3.0-5.0 Tbsp/16 L'),
    ('grasshopper', 'biostadt-malathion-57-ec', '3.0-5.0 Tbsp/16 L'),
    ('armyworm', 'prudent-50-ec', '3.0-5.0 Tbsp/16 L'),
    ('bollworm', 'kozuka', '600-1000 ml/Ha'),
    ('stem borer', 'voter', '50 ml/Ha'),
    ('stem borer', 'cartop', '1000 gm/Ha'),
])
def test_pesticide_dose(pest, product, dose):
    with portal.app.test_request_context():
        page = portal.render_template(pest + '.html', pred=pest)
    shown = re.search(re.escape(product) + r'\.jpg.*?Dose:\s*([^<]+)<', page, re.S)
    assert shown.group(1).strip() == dose


def test_earthworm_page_does_not_recommend_pesticide():
    with portal.app.test_request_context():
        page = portal.render_template('earthworm.html', pred='earthworm')
    assert 'Dose:' not in page
    assert 'img/pesticide' not in page
    assert 'good for your soil' in page
