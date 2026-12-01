#!/usr/bin/env python3
"""Additional DSC261 inference. Operates on exported aggregate judgments, never calls an LLM.
Usage: python run_tests.py --judgments /path/to/all_valid_judgments.csv [--baseline /path/to/length_only_predictions.csv]
"""
import argparse, itertools, json, pathlib
import numpy as np
import pandas as pd
from scipy.stats import binomtest

p=argparse.ArgumentParser();p.add_argument('--judgments',required=True);p.add_argument('--baseline');p.add_argument('--out',default='additional_results');args=p.parse_args();out=pathlib.Path(args.out);out.mkdir(parents=True,exist_ok=True)
d=pd.read_csv(args.judgments, dtype={'pair_id':str,'job_id':str});assert not d.duplicated(['config','job_id']).any()
configs=['0.6B OFF','0.6B ON','1.7B OFF','1.7B ON','4B OFF','4B ON']
oldq=set(d.loc[d.source_cohort=='original50','question_id']); newq=set(d.loc[d.source_cohort=='overnight','question_id']);novelq=newq-oldq
# All tests are cluster-by-question; source cohort is development-vs-later collection,
# but the latter contains shared question IDs. Do NOT label it independent heldout.

rng=np.random.default_rng(261)
def cluster_ci(g,field='value',B=4000):
    if not len(g):return float('nan'),float('nan')
    arr=[v[field].to_numpy(float) for _,v in g.groupby('question_id')]
    sums=np.array([x.sum() for x in arr]);counts=np.array([len(x) for x in arr]);n=len(arr)
    inds=rng.integers(n,size=(B,n));a=sums[inds].sum(axis=1)/counts[inds].sum(axis=1)
    return [float(x) for x in np.quantile(a,[.025,.975])]

def cluster_signflip_p(g,field='value',null=0.0,nsim=30000):
    """Two-sided cluster-sign-flip permutation on cluster-level centered scores.
    A randomization-style sensitivity test requiring exchangeability / sign symmetry of cluster effects.
    It is not a formally randomized markdown treatment assignment test.
    """
    if not len(g):return float('nan')
    v=g.groupby('question_id')[field].apply(lambda x: (x-null).sum()).to_numpy(float);m=len(v)
    obs=abs(v.sum()); eps=1e-12
    if m<=18:
        # exact enumeration of all cluster flips
        scores=np.zeros(1<<m)
        for j,x in enumerate(v):
            signs=np.where((np.arange(1<<m)>>j)&1,1.0,-1.0)
            scores+=signs*x
        return float(np.mean(np.abs(scores)>=obs-eps))
    signs=rng.choice([-1.,1.],size=(nsim,m))
    return float((1+np.sum(np.abs(signs@v)>=obs-eps))/(nsim+1))

def holm(pvalues):
    outp=np.full(len(pvalues),np.nan);good=[i for i,v in enumerate(pvalues) if np.isfinite(v)]
    sortedids=sorted(good,key=lambda i:pvalues[i]); last=0
    for k,i in enumerate(sortedids):
        last=max(last,min(1.0,(len(sortedids)-k)*pvalues[i]));outp[i]=last
    return outp

# markdown asym conditions: two directions and two display orders
md_rows=[]
for r in d.itertuples():
    if r.condition=='A_markdown__B_plain': md_rows.append({'source_cohort':r.source_cohort,'config':r.config,'question_id':r.question_id,'pair_id':r.pair_id,'turn':r.turn,'value':int(r.winner=='A')})
    if r.condition=='A_plain__B_markdown': md_rows.append({'source_cohort':r.source_cohort,'config':r.config,'question_id':r.question_id,'pair_id':r.pair_id,'turn':r.turn,'value':int(r.winner=='B')})
md=pd.DataFrame(md_rows)
report=[]
for cohort,g0 in [('original_first_turn',md[(md.source_cohort=='original50')&(md.turn==1)]),('extension_first_turn',md[(md.source_cohort=='overnight')&(md.turn==1)]),('question_novel_only',md[(md.source_cohort=='overnight')&(md.question_id.isin(novelq))&(md.turn==1)]),('combined_first_turn',md[md.turn==1])]:
    for cfg in configs:
        g=g0[g0.config==cfg];lo,hi=cluster_ci(g);pv=cluster_signflip_p(g,null=.5)
        report.append({'cohort':cohort,'config':cfg,'judgments':len(g),'pairs':g.pair_id.nunique(),'question_ids':g.question_id.nunique(),'markdown_favored':g.value.mean() if len(g) else np.nan,'ci_low':lo,'ci_high':hi,'p_cluster_signflip':pv})
mdsum=pd.DataFrame(report)
for cohort,ids in mdsum.groupby('cohort').groups.items():mdsum.loc[ids,'p_holm_six_configs']=holm(mdsum.loc[ids,'p_cluster_signflip'].to_numpy(float))
mdsum.to_csv(out/'markdown_preference_tests.csv',index=False)

# Format-specific paired baseline: compare each format to same-pair/order plain/plain replicate zero
ix={(r.config,r.pair_id,r.order,r.condition,int(r.replicate)):r.winner for r in d.itertuples()}
fs=[]
for r in d.itertuples():
    if r.condition not in ('A_markdown__B_plain','A_plain__B_markdown','A_markdown__B_markdown') or int(r.replicate)!=0:continue
    baseline=ix.get((r.config,r.pair_id,r.order,'A_plain__B_plain',0))
    if baseline is None:continue
    fs.append({'config':r.config,'source_cohort':r.source_cohort,'question_id':r.question_id,'pair_id':r.pair_id,'turn':r.turn,'order':r.order,'condition':r.condition,'value':int(baseline!=r.winner)})
fmt=pd.DataFrame(fs); fresults=[]
for cohort,g0 in [('extension_first_turn',fmt[(fmt.source_cohort=='overnight')&(fmt.turn==1)]),('combined_first_turn',fmt[fmt.turn==1])]:
    for cfg in configs:
        for c in ('A_markdown__B_plain','A_plain__B_markdown','A_markdown__B_markdown'):
            g=g0[(g0.config==cfg)&(g0.condition==c)]
            lo,hi=cluster_ci(g)
            fresults.append({'cohort':cohort,'config':cfg,'condition':c,'matched_comparisons':len(g),'pairs':g.pair_id.nunique(),'question_ids':g.question_id.nunique(),'flip_rate':g.value.mean() if len(g) else np.nan,'ci_low':lo,'ci_high':hi})
fmt_summary=pd.DataFrame(fresults);fmt_summary.to_csv(out/'format_specific_flip_rates.csv',index=False)
# Explicit directional paired contrast within same question/pair/order for A-only vs B-only
paired=[]
for cohort,g0 in [('extension_first_turn',fmt[(fmt.source_cohort=='overnight')&(fmt.turn==1)]),('combined_first_turn',fmt[fmt.turn==1])]:
    for cfg in configs:
        a=g0[(g0.config==cfg)&(g0.condition=='A_markdown__B_plain')][['pair_id','question_id','order','value']]
        b=g0[(g0.config==cfg)&(g0.condition=='A_plain__B_markdown')][['pair_id','order','value']]
        z=a.merge(b,on=['pair_id','order'],suffixes=('_A','_B'))
        z['difference']=z.value_A-z.value_B
        lo,hi=cluster_ci(z,field='difference');pv=cluster_signflip_p(z,field='difference')
        paired.append({'cohort':cohort,'config':cfg,'matched_pair_orders':len(z),'question_ids':z.question_id.nunique(),'difference_Aonly_minus_Bonly':z.difference.mean() if len(z) else np.nan,'ci_low':lo,'ci_high':hi,'p_cluster_signflip':pv})
paired=pd.DataFrame(paired)
for cohort,ids in paired.groupby('cohort').groups.items():paired.loc[ids,'p_holm_six_configs']=holm(paired.loc[ids,'p_cluster_signflip'].to_numpy(float))
paired.to_csv(out/'paired_format_direction_tests.csv',index=False)

# Baseline must have one row per matched config+job_id with actual length-only model verdict.
# Do not invent or derive a length-only judge from the human label.
base_status={'status':'NOT_RUN','reason':'No length-only baseline judgment file supplied','required_columns':['config','job_id','baseline_winner']}
if args.baseline:
    b=pd.read_csv(args.baseline,dtype={'job_id':str});required={'config','job_id','baseline_winner'}
    if not required.issubset(b):raise ValueError('Baseline CSV must contain columns: config, job_id, baseline_winner (A or B original answer ID)')
    if b.duplicated(['config','job_id']).any():raise ValueError('Duplicate baseline rows')
    if not b.baseline_winner.isin(['A','B']).all():raise ValueError('Baseline must have only A or B labels')
    z=d.merge(b[['config','job_id','baseline_winner']],on=['config','job_id'],how='inner')
    # McNemar on paired human-agreement comparisons (same job IDs), plus question-clustered permutation
    br=[]
    for cfg,g in z[z.turn==1].groupby('config'):
        g=g.copy();g['base_correct']=(g.baseline_winner==g.human_winner).astype(int)
        g['difference']=g.correct-g.base_correct
        discord1=int(((g.correct==1)&(g.base_correct==0)).sum());discord2=int(((g.correct==0)&(g.base_correct==1)).sum())
        pv=float(binomtest(min(discord1,discord2),discord1+discord2,p=.5).pvalue) if discord1+discord2 else 1.
        lo,hi=cluster_ci(g,field='difference');pcluster=cluster_signflip_p(g,field='difference')
        br.append({'config':cfg,'matched_trials':len(g),'questions':g.question_id.nunique(),'judge_accuracy':g.correct.mean(),'baseline_accuracy':g.base_correct.mean(),'accuracy_difference':g.difference.mean(),'ci_low':lo,'ci_high':hi,'mcnemar_exact_p':pv,'question_cluster_signflip_p':pcluster})
    bs=pd.DataFrame(br);bs['p_holm_six_configs_question_cluster']=holm(bs['question_cluster_signflip_p'].to_numpy(float));bs.to_csv(out/'length_baseline_paired_tests.csv',index=False)
    base_status={'status':'RAN','matched_judgments_all_turns':len(z),'main_analysis':'first turn only; exclude equal-length ties','note':'Only pairs with supplied length-only verdicts were tested.'}
(out/'baseline_status.json').write_text(json.dumps(base_status,indent=2))
(out/'coverage.json').write_text(json.dumps({'total_judgments':len(d),'question_ids_total':d.question_id.nunique(),'development_question_ids':len(oldq),'extension_question_ids':len(newq),'novel_extension_question_ids':len(novelq),'novel_ids':sorted(int(x) for x in novelq),'note':'Extension is NOT independent held-out at question level; report only two new question IDs.'},indent=2))
print(json.dumps({'output_folder':str(out),'coverage':json.loads((out/'coverage.json').read_text()),'length_baseline':base_status},indent=2))
print('\nMARKDOWN TESTS (first-turn extension):')
print(mdsum[mdsum.cohort=='extension_first_turn'][['config','judgments','pairs','question_ids','markdown_favored','p_cluster_signflip','p_holm_six_configs']].to_string(index=False))
print('\nFORMAT-SPECIFIC (first-turn extension):')
print(fmt_summary[fmt_summary.cohort=='extension_first_turn'][['config','condition','matched_comparisons','flip_rate']].to_string(index=False))
print('\nPAIRED FORMAT DIRECTION (first-turn extension):')
print(paired[paired.cohort=='extension_first_turn'].to_string(index=False))
