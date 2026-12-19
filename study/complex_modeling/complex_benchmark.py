"""Frozen CPU-only family benchmark, with no provider or production operations."""
import os
for _n in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_n]='1'
import argparse
from datetime import datetime,timezone
import hashlib,importlib,importlib.util,json,math,resource,shutil,signal,subprocess,sys,time,warnings
from pathlib import Path

KEYS=['tool_id','week_start']
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,obj):
    def enc(v):
        if hasattr(v,'isoformat'):return v.isoformat()
        if hasattr(v,'item'):return v.item()
        if isinstance(v,Path):return str(v)
        raise TypeError(type(v).__name__)
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_name(p.name+'.tmp');tmp.write_text(json.dumps(obj,indent=2,default=enc,allow_nan=False)+'\n');tmp.replace(p)
def module(n,p):
    s=importlib.util.spec_from_file_location(n,p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
def model(proto,name):
    pars=dict(proto['families'][name]);path=pars.pop('class_name');mod,cls=path.rsplit('.',1)
    if name=='mlp_small':pars['hidden_layer_sizes']=tuple(pars['hidden_layer_sizes'])
    return getattr(importlib.import_module(mod),cls)(**pars)
def setup(a):
    import numpy as np,pandas as pd
    root=a.root;proto=json.loads((root/'protocol_frozen.json').read_text())
    helper=module('frozen_helper',root/'frozen_code/deeper_models.py');ms=module('frozen_study',root/'frozen_code/model_study.py')
    checks={'helper':root/'frozen_code/deeper_models.py','model_study':root/'frozen_code/model_study.py',
        'analysis_config':root/'frozen_code/analysis_config.json','primary_feature_panel_parquet':a.prior/'primary/feature_panel.parquet',
        'primary_protocol':a.prior/'primary/protocol.json','primary_predictions_csv':a.prior/'primary/predictions.csv','primary_folds':a.prior/'primary/folds.json'}
    for k,p in checks.items():assert sha(p)==proto['input_hashes'][k],(k,p)
    frame=pd.read_parquet(a.prior/'primary/feature_panel.parquet').sort_values(KEYS).reset_index(drop=True)
    assert len(frame)==6000 and not frame.duplicated(KEYS).any()
    old=pd.read_csv(a.prior/'primary/predictions.csv')
    for c in ['week_start','feature_cutoff','label_available_at','train_cutoff']:old[c]=pd.to_datetime(old[c],utc=True)
    ref=old[old.experiment.eq('history_mix_category')].copy()
    assert len(ref)==2550 and len(ref[ref.week_start.dt.year.eq(2026)])==990
    e=float((ref.loc[ref.week_start.dt.year.eq(2026),'prediction_log_growth']-ref.loc[ref.week_start.dt.year.eq(2026),'target_log_growth']).abs().mean())
    assert abs(e-proto['reference']['exact_2026_mae'])<1e-14
    folds=json.loads((a.prior/'primary/folds.json').read_text())
    assert len(folds)==20
    return np,pd,proto,helper,ms,frame,old,ref,folds
def pipe(helper,ms,proto,family,cols):
    from estimator_factory import build_estimator
    view=next(n for n,c in proto['views'].items() if c==cols)
    return build_estimator(family,view,proto)
def numeric(frame,cols):
    import numpy as np
    return frame[cols].astype(float).replace([np.inf,-np.inf],np.nan)
def worker(a):
    np,pd,proto,helper,ms,frame,old,ref,folds=setup(a)
    name=a.family+'__'+a.view;out=a.root/'recipes'/name;out.mkdir(parents=True,exist_ok=True)
    cols=proto['views'][a.view]
    assert all(c in frame for c in cols)
    assert not any(any(s in c for s in ['target','future','eligible','quality']) for c in cols)
    completed=[];foldinfo=[]
    for f in folds:
        month=f['month'];path=out/(month+'.csv');receipt=out/(month+'.json')
        if path.exists() and receipt.exists():
            meta=json.loads(receipt.read_text());assert meta['code_sha256']==sha(__file__) and meta['factory_sha256']==sha(a.root/'estimator_factory.py') and meta['protocol_sha256']==sha(a.root/'protocol_frozen.json') and meta['predictions_sha256']==sha(path)
            completed.append(pd.read_csv(path));foldinfo.append(meta);continue
        if shutil.disk_usage(a.root).free<15*1024**3:raise RuntimeError('15GiB reserve')
        test=ref[ref.week_start.dt.strftime('%Y-%m').eq(month)].merge(frame,on=KEYS,suffixes=('__ref',''),validate='one_to_one').sort_values(['week_start','tool_id']).reset_index(drop=True)
        first=test.week_start.min();cutoff=pd.Timestamp(f['fit_cutoff'])
        train=ms.select_train_rows(frame,cutoff,first).sort_values(['week_start','tool_id']).reset_index(drop=True)
        assert len(train)==f['train_rows'] and len(test)==f['eval_rows']
        assert train.label_available_at.le(cutoff).all() and train.week_start.lt(first).all()
        assert cutoff==test.loc[test.week_start.eq(first),'feature_cutoff'].min()
        dump(a.root/'active_fit.json',{'state':'fitting','recipe':name,'month':month,'started_wall':time.time(),'pid':os.getpid()})
        start=time.perf_counter();cpu=time.process_time()
        with warnings.catch_warnings(record=True) as caught,ms.limited_threads(1):
            warnings.simplefilter('always')
            p=pipe(helper,ms,proto,a.family,cols)
            p.fit(numeric(train,cols),train.target_log_growth.to_numpy(float))
            values=p.predict(numeric(test,cols))
        lower=-np.log1p(test[ms.lag_columns(test)].median(axis=1).to_numpy(float))
        values=np.maximum(values,lower);assert np.isfinite(values).all()
        r=test[KEYS+['feature_cutoff','label_available_at','target_log_growth','target_sustained']].copy()
        r['prediction_log_growth']=values;r['experiment']=name;r['family']=a.family;r['view']=a.view;r['regime']='monthly'
        r['train_cutoff']=cutoff;r['train_rows']=len(train);r['split']=np.where(r.week_start.dt.year.eq(2025),'validation_2025','exploratory_2026')
        tmp=path.with_suffix('.csv.tmp');r.to_csv(tmp,index=False);tmp.replace(path)
        meta={'recipe':name,'month':month,'train_rows':len(train),'test_rows':len(test),'fit_cutoff':cutoff,
            'latest_training_label':train.label_available_at.max(),'wall_seconds':time.perf_counter()-start,'cpu_seconds':time.process_time()-cpu,
            'peak_process_rss_mib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
            'warnings':[{'category':type(w.message).__name__,'message':str(w.message)} for w in caught][:25],
            'predictions_sha256':sha(path),'protocol_sha256':sha(a.root/'protocol_frozen.json'),'code_sha256':sha(__file__),'factory_sha256':sha(a.root/'estimator_factory.py')}
        dump(receipt,meta);completed.append(r);foldinfo.append(meta)
        dump(a.root/'active_fit.json',{'state':'idle','recipe':name,'month':month,'pid':os.getpid()})
        print(json.dumps({'event':'fold_complete','recipe':name,'month':month,'wall_seconds':meta['wall_seconds'],'cpu_seconds':meta['cpu_seconds'],'warnings':len(caught)}),flush=True)
        del p
    result=pd.concat(completed,ignore_index=True)
    assert len(result)==2550 and not result.duplicated(KEYS).any()
    result.to_csv(out/'predictions.csv',index=False)
    dump(out/'complete.json',{'recipe':name,'rows':len(result),'folds':len(foldinfo),'predictions_sha256':sha(out/'predictions.csv'),'protocol_sha256':sha(a.root/'protocol_frozen.json'),'code_sha256':sha(__file__),'factory_sha256':sha(a.root/'estimator_factory.py'),'warning_count':sum(len(f['warnings']) for f in foldinfo)})
def rss_tree(pid):
    pending=[pid];rss=0
    while pending:
        p=pending.pop()
        try:
            text=Path(f'/proc/{p}/status').read_text()
            rss+=next(int(x.split()[1]) for x in text.splitlines() if x.startswith('VmRSS:'))*1024
            pending += [int(x) for x in Path(f'/proc/{p}/task/{p}/children').read_text().split()]
        except (OSError,StopIteration):pass
    return rss
def orchestrate(a):
    proto=json.loads((a.root/'protocol_frozen.json').read_text());pre=json.loads((a.root/'preflight.json').read_text())
    assert pre['protocol_sha256']==sha(a.root/'protocol_frozen.json')
    started=time.monotonic();statuses=[];peak=0
    for family in proto['family_order']:
        why=None
        if not pre['families'][family]['importable']:
            statuses.append({'family':family,'status':'unsupported_import','detail':pre['families'][family]});continue
        for view in proto['views']:
            name=family+'__'+view;receipt=a.root/'recipes'/name/'complete.json'
            if receipt.exists():
                m=json.loads(receipt.read_text());assert m['code_sha256']==sha(__file__) and m['protocol_sha256']==sha(a.root/'protocol_frozen.json')
                statuses.append({'recipe':name,'status':'complete_reused'});continue
            if time.monotonic()-started>proto['resources']['max_run_seconds']:
                statuses.append({'recipe':name,'status':'not_started_total_time_cap'});continue
            command=[sys.executable,str(Path(__file__).resolve()),'worker','--root',str(a.root),'--prior',str(a.prior),'--family',family,'--view',view]
            log=a.root/'logs'/(name+'.log');log.parent.mkdir(exist_ok=True)
            with log.open('a') as stream:
                process=subprocess.Popen(command,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
                why=None
                while process.poll() is None:
                    combined=rss_tree(os.getpid());peak=max(peak,combined)
                    if combined>3*1024**3:why='combined_rss_cap'
                    elif shutil.disk_usage(a.root).free<15*1024**3:why='disk_reserve'
                    elif time.monotonic()-started>5400:why='total_time_cap'
                    active=a.root/'active_fit.json'
                    if active.exists():
                        fit=json.loads(active.read_text())
                        if fit.get('pid')==process.pid and fit.get('state')=='fitting' and time.time()-fit['started_wall']>180:why='per_fit_time_cap'
                    if why:
                        os.killpg(process.pid,signal.SIGTERM)
                        try:process.wait(timeout=5)
                        except subprocess.TimeoutExpired:os.killpg(process.pid,signal.SIGKILL);process.wait()
                        break
                    time.sleep(1)
            status={'recipe':name,'status':'complete' if process.returncode==0 else (why or 'worker_error'),'exit_code':process.returncode}
            statuses.append(status);dump(a.root/'execution_status.json',{'recipes':statuses,'wall_seconds':time.monotonic()-started,'peak_combined_rss_mib':peak/1024**2})
            print(json.dumps(status),flush=True)
            if why in ['disk_reserve','combined_rss_cap','total_time_cap']:break
        if why in ['disk_reserve','combined_rss_cap','total_time_cap']:break
    dump(a.root/'execution_status.json',{'recipes':statuses,'wall_seconds':time.monotonic()-started,'peak_combined_rss_mib':peak/1024**2})
def preflight(a):
    import importlib.metadata as md,platform
    proto=json.loads((a.root/'protocol_frozen.json').read_text());families={}
    for name,r in proto['families'].items():
        try:model(proto,name);families[name]={'importable':True}
        except Exception as e:families[name]={'importable':False,'error':type(e).__name__+': '+str(e)}
    versions={}
    for name in ['numpy','pandas','scipy','scikit-learn','catboost','lightgbm','graphviz','six','threadpoolctl']:
        try:versions[name]=md.version(name)
        except md.PackageNotFoundError:versions[name]=None
    setup(a)  # Compact input SHA/key/label/reference checks only, never a fit.
    r={'protocol_sha256':sha(a.root/'protocol_frozen.json'),'families':families,'versions':versions,'platform':platform.platform(),'python':sys.version,'disk_free_gib':shutil.disk_usage(a.root).free/1024**3,'code_sha256':sha(__file__),'factory_sha256':sha(a.root/'estimator_factory.py'),'source_hash_checks_passed':True,'exact_reference_mae':proto['reference']['exact_2026_mae'],'created_at':datetime.now(timezone.utc)}
    dump(a.root/'preflight.json',r);print(json.dumps(r,default=str,indent=2))
def summarize(a):
    np,pd,proto,helper,ms,frame,old,ref,folds=setup(a);out=a.root/'results';out.mkdir(exist_ok=True)
    pieces=[];state=[];complete={}
    pre=json.loads((a.root/'preflight.json').read_text());members=[n for n in proto['family_order'] if pre['families'][n]['importable']]
    for family in members:
        for view in proto['views']:
            name=family+'__'+view;root=a.root/'recipes'/name;receipt=root/'complete.json'
            if not receipt.exists():state.append({'recipe':name,'status':'incomplete'});continue
            m=json.loads(receipt.read_text());assert m['predictions_sha256']==sha(root/'predictions.csv') and m['code_sha256']==sha(__file__)
            d=pd.read_csv(root/'predictions.csv');assert len(d)==2550
            for c in ['week_start','feature_cutoff','label_available_at','train_cutoff']:d[c]=pd.to_datetime(d[c],utc=True)
            complete[name]=d;pieces.append(d);state.append({'recipe':name,'status':'complete','warning_count':m['warning_count']})
    for view in proto['views']:
        names=[n+'__'+view for n in members]
        if not all(n in complete for n in names):continue
        base=complete[names[0]].sort_values(KEYS).reset_index(drop=True).copy();values=[]
        for n in names:
            d=complete[n].sort_values(KEYS).reset_index(drop=True);assert d[KEYS].equals(base[KEYS]);values.append(d.prediction_log_growth.to_numpy())
        base.prediction_log_growth=np.median(values,axis=0);base.experiment='median__'+view;base.family='median';pieces.append(base)
    for name in ['history_mix_category',*proto['reported_controls']]:
        d=old[old.experiment.eq(name)].copy();d.experiment='reference__'+name;d['family']='reference';d['view']='mix' if name=='history_mix_category' else 'control';pieces.append(d)
    pred=pd.concat(pieces,ignore_index=True);assert not pred.duplicated(['experiment']+KEYS).any()
    metrics=helper.regression_metrics(pred,ms);metrics.to_csv(out/'metrics.csv',index=False)
    pred.to_csv(out/'predictions.csv',index=False);pred.to_parquet(out/'predictions.parquet',index=False)
    mature=pred[pred.week_start.dt.year.eq(2025)&pred.label_available_at.le(pd.Timestamp('2026-01-01',tz='UTC'))]
    permitted=~mature.family.eq('reference')|mature.experiment.eq('reference__history_mix_category')
    selection=helper.regression_metrics(mature[permitted],ms).sort_values(['mae','experiment']);selection.to_csv(out/'selection_matured_2025.csv',index=False)
    selected=selection.iloc[0].experiment
    selected_rows=pred[pred.experiment.eq(selected)].copy();intervals=[]
    for f in folds:
        test=selected_rows[selected_rows.week_start.dt.strftime('%Y-%m').eq(f['month'])]
        if not len(test):continue
        cutoff=pd.Timestamp(f['fit_cutoff']);past=selected_rows[selected_rows.week_start.lt(test.week_start.min())&selected_rows.label_available_at.le(cutoff)]
        if len(past)<200:continue
        residual=past.target_log_growth-past.prediction_log_growth;lo,hi=np.quantile(residual,[.1,.9])
        for _,r in test.iterrows():intervals.append({**{k:r[k] for k in KEYS},'experiment':selected,'fit_cutoff':cutoff,'calibration_rows':len(past),'latest_calibration_label':past.label_available_at.max(),'prediction':r.prediction_log_growth,'lower':r.prediction_log_growth+lo,'upper':r.prediction_log_growth+hi,'actual':r.target_log_growth,'covered':bool(r.prediction_log_growth+lo<=r.target_log_growth<=r.prediction_log_growth+hi)})
    interval=pd.DataFrame(intervals);interval.to_csv(out/'chronological_empirical_intervals.csv',index=False)
    groups=[]
    cats=[c for c in frame if c.startswith('cat__')];mapping=frame.set_index('tool_id')[cats].idxmax(axis=1).groupby(level=0).first()
    for period,d in [('matured2025',mature),('exploratory2026',pred[pred.week_start.dt.year.eq(2026)])]:
        d=d.copy();d['category']=d.tool_id.map(mapping);d['error']=(d.prediction_log_growth-d.target_log_growth).abs()
        for col in ['tool_id','category']:
            for (name,key),g in d.groupby(['experiment',col]):groups.append({'period':period,'experiment':name,'grouping':col,'group':key,'rows':len(g),'mae':g.error.mean()})
    pd.DataFrame(groups).to_csv(out/'all_tool_category_errors.csv',index=False)
    pairs=[]
    for family in [*members,'median']:
        for reference,candidate in [(family+'__history',family+'__mix'),(family+'__mix',family+'__context')]:
            if reference in set(pred.experiment) and candidate in set(pred.experiment):pairs.append((reference,candidate))
    for reference in ['reference__history_mix_category','reference__meta_bias','reference__relative_squared']:
        if selected!=reference:pairs.append((reference,selected))
    d=pred[pred.week_start.dt.year.eq(2026)].copy();d['error']=(d.prediction_log_growth-d.target_log_growth).abs();wide=d.pivot(index=KEYS,columns='experiment',values='error')
    cis=[]
    for reference,candidate in pairs:
        delta=(wide[reference]-wide[candidate]).groupby('week_start').mean().sort_index();assert len(delta)==33
        for block in [8,13]:
            rng=np.random.default_rng(6893+block);starts=rng.integers(0,33,size=(10000,math.ceil(33/block)))
            ix=((starts[:,:,None]+np.arange(block))%33).reshape(10000,-1)[:,:33];b=delta.to_numpy()[ix].mean(axis=1)
            cis.append({'reference':reference,'candidate':candidate,'block_weeks':block,'mae_improvement':delta.mean(),'ci95_low':np.quantile(b,.025),'ci95_high':np.quantile(b,.975),'rows':990,'weeks':33})
    pd.DataFrame(cis).to_csv(out/'paired_8_13_week_intervals.csv',index=False)
    coverage=interval[pd.to_datetime(interval.week_start,utc=True).dt.year.eq(2026)] if len(interval) else interval
    def recipe_record(selected,scope):
        if selected=='reference__history_mix_category':family,view='reference_histgb','mix'
        else:family,view=selected.split('__')
        reports=[json.loads((a.root/n).read_text()) for n in ['runtime_install_report.json','runtime_support_install_report.json']]
        wheels=[{'name':x['metadata']['name'],'version':x['metadata']['version'],'url':x['download_info']['url'],'sha256':x['download_info']['archive_info']['hashes']['sha256']} for report in reports for x in report.get('install',[])]
        return {'selected_by':'matured2025MAEonly','selected':selected,'family':family,'view':view,'scope':scope,
            'reference_reused_exact':True,'as_of':proto['as_of'],'features':proto['views'][view],'source_protocol_sha256':sha(a.root/'protocol_frozen.json'),
            'factory_module':'estimator_factory.py','factory_sha256':sha(a.root/'estimator_factory.py'),'factory_function':'build_estimator',
            'factory_arguments':{'family':family,'view':view,'members':members if family=='median' else None},
            'preprocessing':proto['preprocessing'],'feature_physical_floor':'clipgrowth>=-log1p(past8median)','versions':pre['versions'],'isolated_wheels':wheels,
            'production_promoted':False,'validated_primary_default_changed':False,'context_research_verified_for_primary':False,
            'future_use_requires':'samefeature schema,sourcequality gates,trainlabel maturity andactualpredictiontime. Native-vintage source differsfromfrozenprimary; MethodsLabonly.',
            'weights_created':False,'no_current_refit':'ParentownsnewnativeNovembersnapshot. Noautorefithere.'}
    recipe=recipe_record(selected,'scientific_all_views_exploratory')
    dump(out/'selected_deployment_recipe.json',recipe)
    public_names={n for n in selection.experiment if n=='reference__history_mix_category' or n.endswith('__history') or n.endswith('__mix')}
    public=selection[selection.experiment.isin(public_names)].copy();assert len(public)
    public.to_csv(out/'public_selection_matured_2025.csv',index=False)
    selected_public=public.iloc[0].experiment
    dump(out/'selected_public_recipe.json',recipe_record(selected_public,'optional_methods_lab_native_vintage_only'))
    dump(out/'summary.json',{'selected_2025':selected,'selected_public_2025':selected_public,'complete_learned_recipes':len(complete),'models_with_references':pred.experiment.nunique(),'max_fits':480,'completed_fits':len(complete)*20,'evaluation_rows_each':990,'reference_2026_mae':proto['reference']['exact_2026_mae'],'empirical80pct_2026_rows':len(coverage),'empirical80pct_coverage':float(coverage.covered.mean()) if len(coverage) else None,'empirical80pct_mean_width':float((coverage.upper-coverage.lower).mean()) if len(coverage) else None,'recipe_status':state,'prior_artifacts_mutated':False,'no_fresh_holdout':True,'model_promoted':False})
    dump(out/'manifest.json',{'protocol_sha256':sha(a.root/'protocol_frozen.json'),'code_sha256':sha(__file__),'files':{str(p.relative_to(out)):sha(p) for p in out.rglob('*') if p.is_file() and p.name!='manifest.json'}})
def main():
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['preflight','orchestrate','worker','summarize']);p.add_argument('--root',type=Path,required=True);p.add_argument('--prior',type=Path,required=True);p.add_argument('--family');p.add_argument('--view');a=p.parse_args()
    sys.path.insert(0,str(a.root/'runtime'))
    if a.mode=='preflight':preflight(a)
    elif a.mode=='worker':worker(a)
    elif a.mode=='summarize':summarize(a)
    else:orchestrate(a)
if __name__=='__main__':main()
