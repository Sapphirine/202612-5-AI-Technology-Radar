"""Research evidence and fixed-method comparisons, with no request-time fitting."""
from pathlib import Path
import os
import re
from urllib.parse import urlparse

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from radar.lab_access import load_research_bundle

CHANNELS={'method_topic':'Method or topic attention','software_attention':'Software reference',
          'reported_software_use':'Reported software use'}
REVIEWS={'ai_reviewed_unvalidated':'AI reviewed · human validation pending',
         'rule_candidate_unreviewed':'Rule candidate · not reviewed',
         'discovery_candidate_unverified':'New discovery · identity and timing review pending'}


def public_site():
    return os.environ.get('RADAR_OFFLINE_DEMO') == '1' or os.environ.get('RADAR_PUBLIC_SITE') == '1'


def native_check_summary(quality):
    keys=['profile','status','generated_at','training_rows','training_weeks','fit_count','daily_difference_rows',
        'source_vintage_certified','same_target_matched_models','primary_promoted','warnings','reference_checks']
    return {key:quality[key] for key in keys if key in quality}


def _read_lab(path,tools):
    try:
        # Independent verification is cheap for these bounded JSON files.
        root=Path(path).expanduser().resolve(strict=True)
        return load_research_bundle(root,tools)
    except Exception as error:
        st.warning('The research bundle is unavailable or failed verification. Primary forecasts are separate.')
        if not public_site():
            with st.expander('Research read status'):
                st.text(type(error).__name__+': '+str(error)[:500])
        return None


def _date(value):
    if value is None:
        return 'Unknown'
    try:
        return pd.Timestamp(value).strftime('%b %d, %Y')
    except (ValueError,TypeError):
        return str(value)


def _value(value,digits=2):
    return 'Unknown' if value is None or pd.isna(value) else f'{float(value):,.{digits}f}'


def _records(payload):
    return payload.get('tools',payload.get('rows',[]))


def _paper_url(item):
    for url in [item.get('source_url'),item.get('v1_url')]:
        try:
            parsed=urlparse(url)
            if parsed.scheme == 'https' and parsed.hostname in {'arxiv.org','export.arxiv.org'}:
                return url
        except (ValueError,TypeError):
            pass
    return None


def display_excerpt(item,catalog):
    """Keep the displayed verbatim text short across all cards for one paper."""
    paper=item.get('paper_id')
    cases=sum(case.get('paper_id')==paper for tool in catalog['tools'] for case in tool.get('evidence',[]))
    allowance=24//max(1,cases)
    words=item.get('excerpt','').split()
    if not words or allowance<1:return ''
    if len(words)<=allowance:return ' '.join(words)
    tool=next((x for x in catalog['tools'] if x['tool_id']==item.get('tool_id')), {})
    aliases=[tool.get('tool_id',''),tool.get('pypi_package','')]
    normalize=lambda value:re.sub('[^a-z0-9]','',str(value).lower())
    aliases=[normalize(x) for x in aliases if x]
    center=next((i for i,word in enumerate(words) if any(alias in normalize(word) for alias in aliases)),0)
    start=max(0,min(center-allowance//3,len(words)-allowance))
    return ('... ' if start else '')+' '.join(words[start:start+allowance])+(' ...' if start+allowance<len(words) else '')


def _frame_download(frame,label,key,filename):
    st.download_button(label,frame.to_csv(index=False).encode(),file_name=filename,mime='text/csv',key=key)


def evidence_page(path,tools=None):
    st.header('Where attention becomes evidence')
    st.write('Compare observed demand with paper statements about the actual software. Every example keeps its source, version and review status.')
    bundle=_read_lab(path,tools)
    if bundle is None:
        return
    payloads=bundle['payloads']
    catalog=payloads['evidence_catalog.json']
    by_tool={item['tool_id']:item for item in catalog['tools']}
    latest_records=_records(payloads['latest_evidence.json'])
    with st.expander('Compare observed demand and attention across tools'):
        comparison=pd.DataFrame([{'tool_id':r['tool_id'],'Observed state':r.get('demand_state','Unknown'),
            'Demand week':r.get('demand_week_start'),'Attention-gap week':r.get('aag_week_start'),
            'Attention gap':r.get('aag_value'),
            'Observed median change':r.get('observed_demand',{}).get('median_growth_fraction')} for r in latest_records])
        states=['All']+sorted(comparison['Observed state'].unique().tolist())
        selected_state=st.selectbox('Observed state',states,key='evidence_state_filter')
        if selected_state!='All':comparison=comparison.loc[comparison['Observed state'].eq(selected_state)]
        st.dataframe(comparison,hide_index=True,width='stretch')
        _frame_download(comparison,'Download observed states','observed_states','observed_demand_states.csv')
        st.caption('Observed median change is a fraction of the previous eight-week median. Demand and attention dates differ. These labels describe history and do not identify hype.')
    tool=st.selectbox('Research tool',sorted(by_tool),format_func=lambda t:by_tool[t].get('name',t),key='research_tool')
    entry=by_tool[tool]
    latest={item['tool_id']:item for item in latest_records}.get(tool,{})
    columns=st.columns(3)
    columns[0].metric('Observed demand',latest.get('demand_state','Unknown'))
    columns[0].caption('Trailing download history · week '+_date(latest.get('demand_week_start')))
    columns[1].metric('Attention–demand gap',_value(latest.get('aag_value')))
    columns[1].caption('Descriptive standardized difference · week '+_date(latest.get('aag_week_start')))
    columns[2].metric('Traceable examples',len(entry.get('evidence',[])))
    columns[2].caption('Independent human labels: '+str(entry.get('coverage',{}).get('human_reviewed_count',0)))
    st.caption('Downloads are artifact requests. A positive attention gap describes this captured corpus and is not a validated hype probability or a causal explanation of a forecast.')
    if latest.get('aag_unknown_reason'):
        st.info(latest['aag_unknown_reason'])
    if latest.get('source_scope_note'):
        st.caption(latest['source_scope_note'])
    weekly=payloads['attention_gap_weekly.json']
    rows=pd.DataFrame(weekly.get('rows',[]))
    if len(rows) and 'tool_id' in rows:
        rows=rows.loc[rows.tool_id.eq(tool)].copy()
        if 'week_start' in rows:
            rows['week_start']=pd.to_datetime(rows.week_start,utc=True)
            chart=go.Figure()
            if 'complete_for_descriptive_calculation' in rows:
                valid=rows.complete_for_descriptive_calculation.eq(True)
                for column in ['attention_z','demand_z']:
                    if column in rows:rows.loc[~valid,column]=None
            for column,label,color in [('attention_z','Software attention','#b46436'),('demand_z','Download demand','#187c70')]:
                if column in rows and pd.to_numeric(rows[column],errors='coerce').notna().any():
                    chart.add_trace(go.Scatter(x=rows.week_start,y=rows[column],name=label,line={'color':color,'width':2},connectgaps=False))
            if chart.data:
                chart.add_hline(y=0,line_width=1,line_color='#bcc9bf')
                chart.update_layout(height=280,margin={'l':12,'r':12,'t':10,'b':10},paper_bgcolor='rgba(0,0,0,0)',plot_bgcolor='rgba(0,0,0,0)',yaxis_title='Within-tool standardized level',legend={'orientation':'h'})
                st.plotly_chart(chart,width='stretch',key='attention_demand_chart')
            _frame_download(rows,'Download this tool’s evidence timeline','research_timeline','research_timeline.csv')
    with st.expander('How to read the states and gap'):
        st.write('Sustained growth requires at least six of the last eight complete weeks to exceed the preceding eight-week median by more than 10%. Declining demand has a recent median below 90% of that earlier median. Other positive changes are emerging demand. Incomplete windows remain Unknown.')
        st.write(weekly.get('definition','The gap compares prior-only standardized captured software attention and download demand.'))
        st.caption('These are descriptive observed-history states. They are separate from the eight-week forecast target. Missing or unreviewed paper coverage cannot establish absent attention.')
        st.json(latest)
    st.subheader('Read the source')
    st.caption('The examples below are contextual evidence. AI and rule labels still require independent human review. New discovery cases are kept out of forecast features.')
    for item in entry.get('evidence',[]):
        with st.container(border=True):
            left,right=st.columns([4,1])
            left.markdown('**'+CHANNELS.get(item.get('channel'),'Unresolved relationship')+'**')
            right.caption('Page '+str(item['page_1indexed']) if item.get('page_1indexed') else 'Title / abstract')
            st.text(item.get('title','Untitled paper'))
            st.caption(REVIEWS.get(item.get('review_status'),item.get('review_status','Review pending')))
            excerpt=display_excerpt(item,catalog)
            if excerpt:st.code(excerpt,language=None,wrap_lines=True)
            else:st.caption('Open the source for the full passage.')
            st.write(item.get('statement',''))
            st.caption('Published field: '+_date(item.get('published_at'))+' · Retained: '+_date(item.get('observed_at'))+' · Public-availability vintage uncertified')
            url=_paper_url(item)
            if url:
                st.link_button('Open version-specific paper',url)
            if item.get('quarantined_from_forecast_features'):
                st.caption('Separate discovery-validation set · excluded from forecasting inputs')
            with st.expander('Source identity'):
                st.json({key:item.get(key) for key in ['paper_id','source_kind','source_sha256','specificity','review_status','forecast_feature_eligible','historical_public_availability_certified']})
    with st.expander('Coverage and missing evidence'):
        st.json(entry.get('coverage',{}))
        st.caption('The held-out relationship-review queue is excluded from these examples. A review holdout is not a new forecasting holdout.')
    st.caption('Research publication '+bundle['manifest']['generated_at'])


def _native_preview(payloads):
    native=payloads.get('native_forecast.json')
    if not native or not native.get('forecasts'):
        st.info('A verified captured-request preview is not available. The main Radar continues to use its separately validated primary forecast.')
        return
    quality=payloads.get('native_quality.json',{})
    differences=quality.get('daily_difference_rows')
    detail=(str(differences)+' captured tool-day totals differ from the later primary snapshot. ') if differences else ''
    st.warning('Experimental captured-request vintage. '+detail+'Early captures can undercount demand, so this preview does not replace the canonical primary forecast.')
    st.caption('Feature week '+_date(native.get('feature_week'))+' · Generated '+_date(native.get('generated_at'))+' · Outcome window '+_date(native.get('target_window_start'))+' to '+_date(native.get('target_window_end_exclusive'))+' exclusive')
    frame=pd.DataFrame(native['forecasts'])
    display=[c for c in ['tool_id','captured_baseline_median_requests','history_category_prediction_log_growth',
        'history_mix_category_prediction_log_growth','public_prediction_log_growth','public_predicted_median_requests'] if c in frame]
    shown=frame[display].rename(columns={'captured_baseline_median_requests':'Prior eight-week median requests',
        'history_category_prediction_log_growth':'History reference · predicted log growth',
        'history_mix_category_prediction_log_growth':'HistGB mix · predicted log growth',
        'public_prediction_log_growth':'CatBoost mix · predicted log growth',
        'public_predicted_median_requests':'CatBoost mix · predicted median requests'}) if display else frame
    st.dataframe(shown,hide_index=True,width='stretch')
    st.caption('The preview compares the fixed history/mix references with the serving-eligible CatBoost mix recipe. Every model uses the same captured-request vintage. The main Radar forecast remains separate.')
    if 'public_group_sensitivity' in frame:
        selected=st.selectbox('Preview explanation tool',frame.tool_id.tolist(),key='preview_explanation_tool')
        row=frame.loc[frame.tool_id.eq(selected)].iloc[0]
        values=row['public_group_sensitivity']
        if isinstance(values,dict) and values:
            st.subheader('Model sensitivity')
            sensitivity=pd.DataFrame([{'Input group':name.replace('_',' '),'Change in predicted log growth':value} for name,value in values.items()])
            st.dataframe(sensitivity,hide_index=True,width='stretch')
            st.caption('Actual prediction minus a prediction with one input group replaced by training medians. These differences are nonadditive, noncausal and are not SHAP values. Synthetic median inputs may not describe a real tool.')
    _frame_download(frame,'Download experimental preview','native_preview_download','captured_request_preview.csv')
    with st.expander('Captured-vintage checks and source differences'):
        quality=payloads.get('native_quality.json',{})
        st.json(native_check_summary(quality))


def research_monitoring(path, *, recorded_at=None):
    with st.expander('Research lab refresh and recovery'):
        try:
            from radar.lab_refresh import STALE_SECONDS,stamp
            from datetime import datetime,timezone
            import json
            state_path=Path(path).expanduser().parent/'state.json'
            if state_path.stat().st_size>128*1024:raise ValueError('State exceeds read guard')
            state=json.loads(state_path.read_text())
            as_of = recorded_at if recorded_at is not None else datetime.now(timezone.utc)
            age=(as_of-stamp(state['last_checked_at'])).total_seconds()
            status='Unknown' if not 0<=age<=STALE_SECONDS else 'Needs attention' if state.get('native_error') or state.get('last_error') else 'Checked'
            st.write('Research refresh: **'+status+'**')
            if public_site():
                st.caption('Last check '+_date(state.get('last_checked_at'))+' · Last verified '+_date(state.get('last_validated_at')))
                if state.get('native_error') or state.get('last_error'):
                    st.info('The latest research refresh needs attention. The last verified publication remains available.')
            else:
                st.json({key:state.get(key) for key in ['last_checked_at','last_validated_at','last_status','native_status','native_generated_at','native_retry_at','native_error','last_error']})
            st.caption('This worker checks once per hour, makes no provider queries and preserves the last valid research publication on failure. Paper and forecast source dates remain unchanged when a check is skipped.')
        except (OSError,ValueError,KeyError,TypeError):
            st.caption('Research refresh status is Unknown. Primary monitoring is separate.')


def methods_page(path,tools=None):
    st.header('Methods under a harder test')
    st.write('Compare strong history controls, source ablations and additional model families on the same rows. Model selection uses only labels that matured before 2026.')
    bundle=_read_lab(path,tools)
    if bundle is None:
        return
    payloads=bundle['payloads']
    study=payloads['benchmark.json']
    st.info('All 2026 outcomes were examined earlier. These are exploratory comparisons. Additional complexity and repeated fits do not create a fresh test set.')
    summary=study.get('summary',{})
    columns=st.columns(3)
    columns[0].metric('Additional model fits',summary.get('new_fit_count','Unknown'))
    columns[1].metric('Matched 2026 rows',summary.get('test_rows',990))
    columns[2].metric('Forecast origins',summary.get('test_origins',33))
    tab1,tab2,tab3=st.tabs(['Download-growth benchmark','Dependency declarations','Captured-request preview'])
    with tab1:
        models=pd.DataFrame(study.get('primary_models',[]))
        if len(models):
            if 'selection_rank_2025' in models:
                models=models.sort_values(['selection_rank_2025','model'],na_position='last')
            st.caption('Ordered by matured-2025 selection, not by the already-seen 2026 score. MAE is in eight-week log-growth units. Top-five selections repeat tools and overlap in time.')
            shown=models.copy()
            shown['Model']=shown['family'] if 'family' in shown else shown['model']
            mapping={'feature_view':'Inputs','mae_2025_matured':'2025 MAE','mae_2026_exploratory':'2026 MAE',
                'median_weekly_spearman_2026':'Rank correlation'}
            if 'top5_hits_2026' in shown:shown['Top-five hits']=shown.top5_hits_2026.map(lambda n:str(int(n))+'/165')
            display=['Model']+[name for name in mapping if name in shown]+(['Top-five hits'] if 'Top-five hits' in shown else [])
            st.dataframe(shown[display].rename(columns=mapping).round(4),hide_index=True,width='stretch')
            _frame_download(models,'Download every model comparison','method_comparison_download','model_comparisons.csv')
        names={r['model']:r.get('family',r['model'])+' · '+r.get('feature_view','') for r in study.get('primary_models',[])}
        if study.get('selected_2025_model'):
            st.write('Scientific matured-2025 selection: **'+names.get(study['selected_2025_model'],study['selected_2025_model'])+'**')
        if study.get('selected_public_2025_model'):
            st.write('Serving-eligible matured-2025 selection: **'+names.get(study['selected_public_2025_model'],study['selected_public_2025_model'])+'**')
            st.caption('The serving pool excludes unvalidated research context. It uses the same matured-2025 selection rule, with eligibility fixed before the new fits.')
        if study.get('interpretation'):
            st.write(study['interpretation'])
        heldout=pd.DataFrame(study.get('heldout_models',[]))
        if len(heldout):
            with st.expander('Transfer to tools excluded from fitting'):
                st.write(study.get('heldout_note',''))
                st.dataframe(heldout,hide_index=True,width='stretch')
                st.caption('The zero-growth control ties every tool and does not provide a meaningful growth ranking. These results use the same already-examined outcome period.')
        with st.expander('Source ablations and uncertainty'):
            for name in ['source_ablations','paired_intervals']:
                rows=pd.DataFrame(study.get(name,[]))
                if len(rows):
                    st.dataframe(rows,hide_index=True,width='stretch')
            st.caption('Paired time blocks condition on fixed forecasts and this cohort. They do not include all fitting, model-selection or multiple-comparison uncertainty.')
        with st.expander('Fixed protocol, feasibility and convergence'):
            st.json(study.get('protocol',{}))
            st.json(study.get('method_status',{}))
    with tab2:
        secondary=payloads['secondary_study.json']
        st.write('A complementary outcome: other distributions making their first retained dated dependency declaration. This includes other selected cohort packages. It measures declared requirements, not installations or people.')
        st.caption('Coverage selected before 2025 · 13 tools · 429 matched 2026 rows · 33 origins. This target is separate from download growth.')
        for title,key in [('Log-growth target','log_target_models'),('Direct-count target','count_target_models')]:
            st.subheader(title)
            rows=pd.DataFrame(secondary.get(key,[]))
            if len(rows):
                if key=='count_target_models':
                    ranks={r['model']:i for i,r in enumerate(secondary.get('count_selection_2025',[]))}
                    rows['_selection_rank']=rows.model.map(ranks)
                    rows=rows.sort_values('_selection_rank',na_position='last')
                rows['Model']=rows.model.str.replace('count_','',regex=False).str.replace('_',' ',regex=False)
                columns=['Model']+[c for c in ['mae_log_growth','mae_count'] if c in rows]
                st.dataframe(rows[columns].rename(columns={'mae_log_growth':'Log-growth MAE','mae_count':'Count MAE'}).round(4),hide_index=True,width='stretch')
        st.write('Persistence wins matured-2025 selection for direct counts. A small log-target improvement does not imply lower raw-count error. Context does not reliably beat the strong controls.')
    with tab3:
        _native_preview(payloads)
    st.caption('Research bundle '+bundle['manifest']['generated_at']+' · No provider queries or training occur when you change a view.')
