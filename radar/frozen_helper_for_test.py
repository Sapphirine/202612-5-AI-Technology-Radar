"""Frozen preprocessing used in the original HistGB sensitivity benchmark."""
SEED = 6893

def pipeline(ms, columns, primary, classifier=None):
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    main=[c for c in columns if c in primary]
    extra=[c for c in columns if c not in primary]
    transforms=[]
    if main: transforms.append(('primary',SimpleImputer(strategy='median',add_indicator=True,keep_empty_features=True),main))
    if extra: transforms.append(('extra',SimpleImputer(strategy='median',add_indicator=False,keep_empty_features=True),extra))
    p=ms.build_pipeline('histgb',n_jobs=1)
    p.set_params(imputer=ColumnTransformer(transforms,remainder='drop',sparse_threshold=0))
    if classifier=='histgb':
        p.set_params(model=HistGradientBoostingClassifier(learning_rate=.05,max_iter=120,max_leaf_nodes=8,
            max_depth=3,min_samples_leaf=20,l2_regularization=10,early_stopping=False,random_state=SEED))
    elif classifier=='logistic':
        p.set_params(model=LogisticRegression(C=1,max_iter=1000,solver='lbfgs',random_state=SEED))
    return p
