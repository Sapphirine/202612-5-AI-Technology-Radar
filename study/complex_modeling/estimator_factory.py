"""Reusable frozen estimators for the optional native-vintage Methods Lab.

Caller supplies date/quality-gated training rows and clips predicted log growth
at -log1p(past-eight-week median). This module has no source or publishing calls.
"""
import importlib
import numpy as np
from sklearn.base import BaseEstimator,RegressorMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

def build_estimator(family,view,protocol,*,members=None):
    if family=='median':return FrozenMedianRegressor(view,protocol,tuple(members or protocol['family_order']))
    cols=protocol['views'][view]
    primary=set(protocol['primary_indicator_columns'])
    transforms=[]
    for label,fields,indicators in [('primary',[c for c in cols if c in primary],True),('extra',[c for c in cols if c not in primary],False)]:
        if fields:transforms.append((label,SimpleImputer(strategy='median',add_indicator=indicators,keep_empty_features=True),fields))
    if family=='reference_histgb':
        learner=HistGradientBoostingRegressor(loss='absolute_error',learning_rate=.05,max_iter=120,max_leaf_nodes=8,max_depth=3,min_samples_leaf=20,l2_regularization=10,early_stopping=False,random_state=6893)
    else:
        pars=dict(protocol['families'][family]);path=pars.pop('class_name');mod,cls=path.rsplit('.',1)
        if family=='mlp_small':pars['hidden_layer_sizes']=tuple(pars['hidden_layer_sizes'])
        learner=getattr(importlib.import_module(mod),cls)(**pars)
    return Pipeline([('imputer',ColumnTransformer(transforms,remainder='drop',sparse_threshold=0)),('scaler',StandardScaler()),('model',learner)])

class FrozenMedianRegressor(RegressorMixin,BaseEstimator):
    def __init__(self,view,protocol,members):
        self.view=view;self.protocol=protocol;self.members=members
    def fit(self,X,y):
        self.estimators_=[build_estimator(n,self.view,self.protocol) for n in self.members]
        for p in self.estimators_:p.fit(X,y)
        self.n_features_in_=X.shape[1]
        return self
    def predict(self,X):return np.median([p.predict(X) for p in self.estimators_],axis=0)
