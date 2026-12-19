"""Post-selection heldout-tool diagnostic. No algorithm or outcome search."""
import os
for n in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[n]='1'
from pathlib import Path
import argparse,hashlib,json,math,resource,signal,subprocess,sys,time,warnings
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent));sys.path.insert(0,str(ROOT.parent/'runtime'))
import complex_benchmark as base
def worker(a):
    np,pd,proto,helper,ms,frame,old,ref,folds=base.setup(a)
    gp=json.loads((ROOT/'generalization_protocol_v1.json').read_text())
    assert base.sha(a.root/'protocol_frozen.json')==gp['parent_protocol_sha256']
    assert base.sha(a.root/'estimator_factory.py')==gp['factory_sha256']
    from estimator_factory import build_estimator
    pieces=[];receipts=[];cols=proto['views']['mix'];nfit=0
    for group,heldout in gp['groups'].items():
        assert len(heldout)==5
        for f in folds:
            month=f['month'];cutoff=pd.Timestamp(f['fit_cutoff'])
            test=ref[ref.week_start.dt.strftime('%Y-%m').eq(month)&ref.tool_id.isin(heldout)].merge(frame,on=base.KEYS,suffixes=('__ref',''),validate='one_to_one').sort_values(['week_start','tool_id']).reset_index(drop=True)
            train=ms.select_train_rows(frame,cutoff,test.week_start.min())
            train=train[~train.tool_id.isin(heldout)].sort_values(['week_start','tool_id']).reset_index(drop=True)
            assert not set(train.tool_id)&set(heldout)
            assert train.label_available_at.le(cutoff).all() and train.week_start.lt(test.week_start.min()).all()
            lower=-np.log1p(test[ms.lag_columns(test)].median(axis=1).to_numpy(float))
            for family in gp['algorithms']:
                record=ROOT/'folds'/group/family/(month+'.csv');meta=record.with_suffix('.json');record.parent.mkdir(parents=True,exist_ok=True)
                if record.exists() and meta.exists():
                    j=json.loads(meta.read_text());assert j['code_sha256']==base.sha(__file__) and j['predictions_sha256']==base.sha(record)
                    pieces.append(pd.read_csv(record));receipts.append(j);nfit+=1;continue
                base.dump(ROOT/'active_fit.json',{'state':'fitting','group':group,'family':family,'month':month,'pid':os.getpid(),'started_wall':time.time()})
                start=time.perf_counter();cpu=time.process_time()
                with warnings.catch_warnings(record=True) as caught,ms.limited_threads(1):
                    warnings.simplefilter('always');p=build_estimator(family,'mix',proto)
                    p.fit(base.numeric(train,cols),train.target_log_growth.to_numpy(float));values=p.predict(base.numeric(test,cols))
                values=np.maximum(values,lower);assert np.isfinite(values).all()
                r=test[base.KEYS+['feature_cutoff','label_available_at','target_log_growth','target_sustained']].copy()
                r['prediction_log_growth']=values;r['experiment']=family;r['group']=group;r['train_cutoff']=cutoff;r['train_rows']=len(train)
                r['split']=np.where(r.week_start.dt.year.eq(2025),'validation_2025','exploratory_2026');r['regime']='monthly'
                r.to_csv(record,index=False)
                j={'group':group,'heldout_tools':heldout,'training_tool_ids':sorted(set(train.tool_id)),'train_rows':len(train),'test_rows':len(test),'month':month,'family':family,'fit_cutoff':cutoff,'max_training_label':train.label_available_at.max(),
                    'cpu_seconds':time.process_time()-cpu,'wall_seconds':time.perf_counter()-start,'peak_rss_mib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
                    'warnings':[str(w.message) for w in caught],'predictions_sha256':base.sha(record),'code_sha256':base.sha(__file__),'factory_sha256':gp['factory_sha256'],'protocol_sha256':base.sha(ROOT/'generalization_protocol_v1.json')}
                base.dump(meta,j);receipts.append(j);pieces.append(r);nfit+=1
                base.dump(ROOT/'active_fit.json',{'state':'idle','completed_fits':nfit,'group':group,'family':family,'month':month,'pid':os.getpid()});del p
    d=pd.concat(pieces,ignore_index=True)
    for name in ['four_week_logchange_heuristic','zero_growth_persistence']:
        t=ref.merge(frame[base.KEYS+['dl_log_change_4w',*ms.lag_columns(frame)]],on=base.KEYS,validate='one_to_one')
        lower=-np.log1p(t[ms.lag_columns(t)].median(axis=1).to_numpy(float))
        vals=t.dl_log_change_4w.to_numpy(float) if name.startswith('four') else np.zeros(len(t))
        r=t[base.KEYS+['feature_cutoff','label_available_at','target_log_growth','target_sustained','split']].copy();r['prediction_log_growth']=np.maximum(vals,lower);r['experiment']=name;r['regime']='zero_fit'
        mapping={tool:group for group,tools in gp['groups'].items() for tool in tools};r['group']=r.tool_id.map(mapping);pieces.append(r)
    pred=pd.concat(pieces,ignore_index=True)
    for c in ['week_start','feature_cutoff','label_available_at','train_cutoff']:pred[c]=pd.to_datetime(pred[c],utc=True)
    assert nfit==240 and not pred.duplicated(['experiment']+base.KEYS).any()
    for name,g in pred.groupby('experiment'):assert len(g)==2550 and len(g[g.week_start.dt.year.eq(2026)])==990
    out=ROOT/'results';out.mkdir(exist_ok=True);pred.to_csv(out/'predictions.csv',index=False);pred.to_parquet(out/'predictions.parquet',index=False)
    helper.regression_metrics(pred,ms).to_csv(out/'metrics.csv',index=False)
    group_rows=[]
    for (name,split,group),g in pred.groupby(['experiment','split','group']):group_rows.append({'experiment':name,'split':split,'group':group,'rows':len(g),'mae':(g.prediction_log_growth-g.target_log_growth).abs().mean()})
    pd.DataFrame(group_rows).to_csv(out/'all_group_errors.csv',index=False)
    tool_rows=[]
    for (name,split,tool),g in pred.groupby(['experiment','split','tool_id']):tool_rows.append({'experiment':name,'split':split,'tool_id':tool,'rows':len(g),'mae':(g.prediction_log_growth-g.target_log_growth).abs().mean()})
    pd.DataFrame(tool_rows).to_csv(out/'all_tool_errors.csv',index=False)
    t=pred[pred.week_start.dt.year.eq(2026)].copy();t['error']=(t.prediction_log_growth-t.target_log_growth).abs();w=t.pivot(index=base.KEYS,columns='experiment',values='error')
    cis=[]
    for reference in ['reference_histgb','four_week_logchange_heuristic','zero_growth_persistence']:
        delta=(w[reference]-w.catboost_mae).groupby('week_start').mean().sort_index()
        for block in [8,13]:
            rng=np.random.default_rng(6893+block);starts=rng.integers(0,33,size=(10000,math.ceil(33/block)));ix=((starts[:,:,None]+np.arange(block))%33).reshape(10000,-1)[:,:33];values=delta.to_numpy()[ix].mean(axis=1)
            cis.append({'reference':reference,'candidate':'catboost_mae','block_weeks':block,'mae_improvement':delta.mean(),'ci95_low':np.quantile(values,.025),'ci95_high':np.quantile(values,.975),'rows':990,'weeks':33})
    pd.DataFrame(cis).to_csv(out/'paired_8_13_week_intervals.csv',index=False)
    base.dump(out/'summary.json',{'completed_fits':nfit,'models':4,'rows_each':2550,'eval2026_rows_each':990,'heldout_groups':gp['groups'],'warnings':sum(len(j['warnings']) for j in receipts),'cpu_seconds':sum(j['cpu_seconds'] for j in receipts),'wall_fit_seconds':sum(j['wall_seconds'] for j in receipts),'post_selection_diagnostic':True,'no_new_selection':True,'model_promoted':False})
    base.dump(out/'manifest.json',{'code_sha256':base.sha(__file__),'protocol_sha256':base.sha(ROOT/'generalization_protocol_v1.json'),'factory_sha256':gp['factory_sha256'],'files':{str(p.relative_to(out)):base.sha(p) for p in out.rglob('*') if p.is_file() and p.name!='manifest.json'}})
def controller(a):
    import shutil
    with (ROOT/'worker.log').open('a') as f:
        p=subprocess.Popen([sys.executable,str(Path(__file__).resolve()),'worker','--root',str(a.root),'--prior',str(a.prior)],stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
        start=time.monotonic();peak=0;reason=None
        while p.poll() is None:
            rss=base.rss_tree(os.getpid());peak=max(peak,rss)
            if rss>3*1024**3:reason='rss_cap'
            elif shutil.disk_usage(ROOT).free<15*1024**3:reason='disk_reserve'
            elif time.monotonic()-start>900:reason='900s_cap'
            active=ROOT/'active_fit.json'
            if active.exists():
                v=json.loads(active.read_text())
                if v.get('state')=='fitting' and time.time()-v['started_wall']>180:reason='per_fit_cap'
            if reason:
                os.killpg(p.pid,signal.SIGTERM)
                try:p.wait(timeout=5)
                except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);p.wait()
                break
            time.sleep(1)
    base.dump(ROOT/'execution_status.json',{'exit_code':p.returncode,'reason':reason,'wall_seconds':time.monotonic()-start,'peak_combined_rss_mib':peak/1024**2})
    if p.returncode:raise SystemExit(p.returncode)
    print((ROOT/'results/summary.json').read_text(),flush=True)
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['run','worker']);parser.add_argument('--root',type=Path,required=True);parser.add_argument('--prior',type=Path,required=True);args=parser.parse_args()
    (worker if args.mode=='worker' else controller)(args)
