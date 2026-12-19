"""Bounded, read-only exploratory robustness study. No provider or publication code."""
import os
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import platform
import shutil
import sys
from datetime import datetime, timezone
import numpy as np
import pandas as pd

KEYS = ['tool_id', 'week_start']
SEED = 6893

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    def default(x):
        if isinstance(x, (pd.Timestamp, datetime)): return x.isoformat()
        if isinstance(x, np.generic): return x.item()
        if isinstance(x, Path): return str(x)
        raise TypeError(type(x).__name__)
    path.write_text(json.dumps(obj, indent=2, default=default, allow_nan=False)+'\n')

def load_module(name, path):
    spec=importlib.util.spec_from_file_location(name,path)
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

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

def numeric(frame, cols):
    return frame[cols].astype(float).replace([np.inf,-np.inf],np.nan)

def regression_metrics(pred,ms):
    rows=[]
    for (experiment,regime,split),part in pred.groupby(['experiment','regime','split']):
        ranked=ms.add_prediction_ranks(part.assign(model=experiment))
        metrics=ms.calculate_metrics(ranked)[0][0]
        metrics.update(experiment=experiment,regime=regime,split=split)
        rows.append(metrics)
    return pd.DataFrame(rows)

def classification_metrics(pred):
    from sklearn.metrics import brier_score_loss,log_loss,roc_auc_score,average_precision_score
    rows=[]
    for (name,split),part in pred.groupby(['model','split']):
        p=np.clip(part.probability.to_numpy(float),1e-6,1-1e-6)
        y=part.target_sustained.astype(int).to_numpy()
        hits=[]
        for _,week in part.groupby('week_start'):
            hits.append(week.sort_values(['probability','tool_id'],ascending=[False,True]).head(5).target_sustained.mean())
        rows.append(dict(model=name,split=split,brier=brier_score_loss(y,p),log_loss=log_loss(y,p,labels=[0,1]),
            roc_auc=roc_auc_score(y,p),average_precision=average_precision_score(y,p),precision_at_5=float(np.mean(hits)),
            prevalence=float(y.mean()),n_rows=len(part),n_weeks=part.week_start.nunique()))
    return pd.DataFrame(rows)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--prior',type=Path,required=True)
    ap.add_argument('--study-code',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True)
    args=ap.parse_args()
    if args.output.exists(): raise FileExistsError(args.output)
    if shutil.disk_usage(args.prior).free<15*1024**3: raise RuntimeError('15 GiB free-space reserve required')
    args.output.mkdir(parents=True)
    ms=load_module('frozen_model_study',args.study_code)
    source=args.prior/'results/analysis_features.parquet'
    frame=ms.normalize_frame(pd.read_parquet(source))
    frame=frame.sort_values(KEYS).reset_index(drop=True)
    cfg=json.loads((args.prior/'results/analysis_config.json').read_text())
    groups=cfg['groups']
    history=sorted(groups['history'])
    base=sorted(groups['base'])
    mix=sorted(set(base+groups['composition']))
    history_mix=sorted(set(history+groups['composition']))
    noage=[c for c in history if c!='tool_age_weeks']
    noage_mix=sorted(set(noage+groups['composition']))
    rel=[]
    median=frame[[f'dl_lag_{i}' for i in range(8)]].median(axis=1)
    frame['_actual_target_baseline']=median
    for i in range(8):
        c=f'relative_lag_{i}'
        frame[c]=np.log1p(frame[f'dl_lag_{i}'])-np.log1p(median)
        rel.append(c)
    rel+=['dl_log_change_1w','dl_log_change_4w','dl_log_change_8w']
    recipes={
        'history_age':history,'release_base':base,'full_mix':mix,
        'history_mix_no_release':history_mix,'history_no_age':noage,'mix_no_age':noage_mix,
        'relative_history':rel,'relative_mix':sorted(set(rel+groups['composition'])),
        'mix_no_country':[c for c in mix if 'country' not in c],
    }
    asof=pd.Timestamp(cfg['as_of'])
    mask=(frame.coverage_complete & frame.prediction_eligible & frame.target_log_growth.notna()
          & frame.target_sustained.notna() & frame.label_available_at.le(asof)
          & ms.valid_lag_mask(frame,ms.lag_columns(frame)))
    evaluation=frame[mask & frame.week_start.ge(pd.Timestamp('2025-01-06',tz='UTC'))].copy()
    evaluation['month']=evaluation.week_start.dt.strftime('%Y-%m')
    evaluation['split']=np.where(evaluation.week_start.dt.year.eq(2025),'validation_2025','exploratory_2026')
    tools=sorted(frame.tool_id.unique())
    # Assignment depends on IDs only, never outcomes. Keep complete weekly cohort at scoring.
    tool_folds={tool:i%5 for i,tool in enumerate(sorted(tools,key=lambda t:hashlib.sha256(t.encode()).hexdigest()))}
    primary=set(base)
    delayed=frame.copy()
    for c in sorted(set(history+mix)):
        delayed[c]=frame.groupby('tool_id',sort=False)[c].shift(4)
    protocol=dict(created_at=datetime.now(timezone.utc),study='deeper exploratory robustness and direct sustained-growth classification',
        source_sha256=sha(source),source_config_sha256=sha(args.prior/'results/analysis_config.json'),
        source_predictions_sha256=sha(args.prior/'results/full_cohort/predictions.parquet'),
        model_code_sha256=sha(args.study_code),runner_sha256=sha(__file__),as_of=asof,
        fixed_before_new_fits=True,model_selection='No new winner selected or production model changed',
        prior_selection='Keep fixed 2025-selected full composition candidate as reference',
        recipes=recipes,regimes=['monthly','fixed_2026_01_01','recent_104_calendar_weeks','all_features_delayed_4w','five_group_heldout_tools'],
        classification=['monthly prevalence','logistic history/mix','histgb history/mix'],tool_folds=tool_folds,
        target='ln(1+future8_median)-ln(1+past8_median), outcome t+2..t+9',
        sustained='at least 6/8 future weeks >110% of past8 median',
        leakage_rules='label_available_at<=monthly fit cutoff, week before forecast, train-only imputation and scaling',
        classification_selection='No tuning or classifier selection. Diagnostic comparison with fixed settings.',
        uncertainty='paired time-block analysis and matured prior out-of-fold residual interval diagnostics',
        provider_requests=0,production_mutations=False,threads=1,seed=SEED,
        limits=['2026 outcomes previously examined, exploratory only','historical source public availability is uncertified',
                '30 surviving present-day libraries, held-out-tool folds conditional on this cohort',
                'overlapping outcome windows create serial dependence','requests do not measure people, installations or causality'],
        versions={'python':platform.python_version(),'numpy':np.__version__,'pandas':pd.__version__})
    save(args.output/'protocol.json',protocol)
    parts=[];class_parts=[];folds=[]
    def fit_predict(train,test,columns,name,regime,cutoff,heldout=None):
        assert train.label_available_at.le(cutoff).all()
        assert train.week_start.lt(test.week_start.min()).all()
        if heldout is not None: assert not set(train.tool_id)&set(test.tool_id)
        with ms.limited_threads(1):
            p=pipeline(ms,columns,primary)
            p.fit(numeric(train,columns),train.target_log_growth.astype(float))
            values=p.predict(numeric(test,columns))
        lower=-np.log1p(test['_actual_target_baseline'].to_numpy(float))
        r=test[KEYS+['feature_cutoff','label_available_at','target_log_growth','target_sustained','split']].copy()
        r['prediction_log_growth']=np.maximum(values,lower)
        r['experiment']=name;r['regime']=regime;r['train_cutoff']=cutoff;r['train_rows']=len(train)
        r['heldout_fold']=-1 if heldout is None else heldout
        assert np.isfinite(r.prediction_log_growth).all()
        parts.append(r)
    for month,test in evaluation.groupby('month',sort=True):
        test=test.sort_values(['week_start','tool_id']).reset_index(drop=True)
        first=test.week_start.min();cutoff=test.loc[test.week_start.eq(first),'feature_cutoff'].min()
        train=ms.select_train_rows(frame,cutoff,first).sort_values(['week_start','tool_id']).reset_index(drop=True)
        assert train.week_start.nunique()>=52
        folds.append(dict(month=month,cutoff=cutoff,training_rows=len(train),evaluation_rows=len(test),
            latest_train_label=train.label_available_at.max()))
        for name,cols in recipes.items(): fit_predict(train,test,cols,name,'monthly',cutoff)
        # Classification labels are independently known at precisely the same training gate.
        for kind,cols,label in [('logistic',history,'history'),('logistic',mix,'mix'),('histgb',history,'history'),('histgb',mix,'mix')]:
            with ms.limited_threads(1):
                p=pipeline(ms,cols,primary,classifier=kind)
                p.fit(numeric(train,cols),train.target_sustained.astype(int))
                probability=p.predict_proba(numeric(test,cols))[:,1]
            out=test[KEYS+['target_sustained','label_available_at','split']].copy()
            out['model']=kind+'_'+label;out['probability']=probability;out['train_cutoff']=cutoff
            class_parts.append(out)
        out=test[KEYS+['target_sustained','label_available_at','split']].copy()
        out['model']='training_prevalence';out['probability']=train.target_sustained.mean();out['train_cutoff']=cutoff
        class_parts.append(out)
        if test.week_start.dt.year.iloc[0]==2026:
            frozen_cutoff=pd.Timestamp('2026-01-01',tz='UTC')
            frozen_train=ms.select_train_rows(frame,frozen_cutoff,pd.Timestamp('2026-01-05',tz='UTC')).sort_values(['week_start','tool_id']).reset_index(drop=True)
            recent=train[train.week_start.ge(cutoff-pd.Timedelta(weeks=104))].copy()
            # Four-week conservative reporting delay, not proof of historical availability.
            delayed_train=ms.select_train_rows(delayed,cutoff,first).sort_values(['week_start','tool_id']).reset_index(drop=True)
            delayed_test=delayed.merge(test[KEYS+['split']],on=KEYS,how='inner',validate='one_to_one').sort_values(['week_start','tool_id']).reset_index(drop=True)
            for name,cols in [('history_age',history),('full_mix',mix)]:
                fit_predict(frozen_train,test,cols,name,'fixed_2026_01_01',frozen_cutoff)
                fit_predict(recent,test,cols,name,'recent_104_calendar_weeks',cutoff)
                fit_predict(delayed_train,delayed_test,cols,name,'all_features_delayed_4w',cutoff)
                for fold in range(5):
                    held=set(t for t,k in tool_folds.items() if k==fold)
                    tr=train[~train.tool_id.isin(held)].copy()
                    te=test[test.tool_id.isin(held)].copy()
                    fit_predict(tr,te,cols,name,'five_group_heldout_tools',cutoff,fold)
        print(json.dumps(dict(event='month_complete',month=month,regression_parts=len(parts),classification_parts=len(class_parts))),flush=True)
    pred=pd.concat(parts,ignore_index=True)
    cls=pd.concat(class_parts,ignore_index=True)
    assert not pred.duplicated(['experiment','regime']+KEYS).any()
    for _,p in pred.groupby(['experiment','regime']):
        for year,sub in p.groupby(p.week_start.dt.year):
            expected=1560 if year==2025 else 990
            assert len(sub)==expected,(year,len(sub))
    pred.to_parquet(args.output/'regression_predictions.parquet',index=False)
    cls.to_parquet(args.output/'classification_predictions.parquet',index=False)
    metrics=regression_metrics(pred,ms)
    metrics.to_csv(args.output/'regression_metrics.csv',index=False)
    classification_metrics(cls).to_csv(args.output/'classification_metrics.csv',index=False)
    save(args.output/'folds.json',folds)
    # Reproduction is mandatory before interpreting newly fitted variants.
    old=pd.read_parquet(args.prior/'results/full_cohort/predictions.parquet')
    old['week_start']=pd.to_datetime(old.week_start,utc=True)
    checks=[]
    for new,prior in [('history_age','histgb_history'),('release_base','histgb_base'),('full_mix','histgb_composition')]:
        left=pred[pred.experiment.eq(new)&pred.regime.eq('monthly')]
        paired=left.merge(old[old.model.eq(prior)][KEYS+['prediction_log_growth']],on=KEYS,suffixes=('','_prior'),validate='one_to_one')
        error=float((paired.prediction_log_growth-paired.prediction_log_growth_prior).abs().max())
        assert len(paired)==2550 and error<1e-10,(new,len(paired),error)
        checks.append(dict(experiment=new,prior=prior,n=len(paired),max_abs_difference=error))
    save(args.output/'baseline_reproduction.json',checks)
    save(args.output/'manifest.json',dict(finished_at=datetime.now(timezone.utc),provider_requests=0,model_promoted=False,
        files={str(p.relative_to(args.output)):sha(p) for p in args.output.rglob('*') if p.is_file()}))
    print(json.dumps(dict(event='complete',output=str(args.output),regression_rows=len(pred),classification_rows=len(cls))),flush=True)

if __name__=='__main__': main()
