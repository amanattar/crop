"""Builds the crop recommendation model from Data/crop_recommendation.csv.

It is the same 13-model soft vote as crop_model.ipynb. Training takes a few
seconds, so the app does it at startup. A saved .pkl only opens reliably with
the scikit-learn version that wrote it, which is what tied the app to old
packages before.
"""
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC


def _svc(**options):
    # Replaces SVC(probability=True), which scikit-learn is removing
    return CalibratedClassifierCV(SVC(**options), ensemble=False)


def build_model():
    models = [('SVC', _svc(gamma='auto'))]
    models += [('svm%d' % degree, _svc(kernel='poly', degree=degree))
               for degree in range(1, 6)]
    models += [('rf', RandomForestClassifier(n_estimators=21, random_state=0)),
               ('gnb', GaussianNB())]
    models += [('knn%d' % k, KNeighborsClassifier(n_neighbors=k))
               for k in (1, 3, 5, 7, 9)]
    return VotingClassifier(estimators=models, voting='soft')


def train_crop_model(csv_path):
    crops = pd.read_csv(csv_path)
    features = crops.drop(columns='label').to_numpy()
    return build_model().fit(features, crops['label'].to_numpy())
