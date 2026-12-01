import json,pathlib,numpy as np,pandas as pd
from collections import Counter
P=pathlib.Path('/mnt/data'); O=P/'DSC261_Expanded_Analysis';O.mkdir(exist_ok=True)
mapcfg={'06b_off':'0.6B OFF','06b_on':'0.6B ON','17b_off':'1.7B OFF','17b_on':'1.7B ON','4b_off':'4B OFF','4b_on':'4B ON'}
orig=pd.read_csv(P/'mtbench_pilot_100.csv'); newpairs=pd.read_csv(P/'overnight_pairs(1).csv'); earlier=pd.read_csv(P/'DSC261_Final_2026_Analysis/judgments_50_valid.csv'); full19=pd.DataFrame([json.loads(z) for z in open(P/'full19_results.jsonl') if z.strip()]); over=pd.DataFrame([json.loads(z) for z in open(P/'overnight_results.jsonl') if z.strip()]);
assert len(orig)==100 and len(newpairs)==120; assert len(over)==3969
# original paired 50
old=earlier.copy();old['source_cohort']='original50'; old=old.drop(columns=['cohort']);old=old.merge(orig[['pair_id','question_id','turn']].drop_duplicates('pair_id'),on='pair_id',how='left',validate='many_to_one');assert old.question_id.notna().all()
# original configs all 6 + 8b? earlier file 6 only
print('original counts',old.groupby('config').size().to_dict())
rows=[]
for r in over.to_dict('records'):
 if r.get('status')!='ok' or r.get('judge_winner_original') not in ('A','B'):continue
 first='A' if r['order']=='AB' else 'B';winner=r['judge_winner_original']
 rows.append({'config':mapcfg[r['configuration']],'pair_id':r['pair_id'],'job_id':r['job_id'],'condition':r['condition'],'order':r['order'],'replicate':r['replicate'],'human_winner':r['human_winner'],'winner':winner,'correct':int(winner==r['human_winner']),'selected_first':int(winner==first),'question_id':int(r['question_id']),'turn':int(r['turn']),'source_cohort':'overnight'})
new=pd.DataFrame(rows)
cols=list(new.columns); old=old[cols]; merged=pd.concat([old,new],ignore_index=True);assert not merged.duplicated(['config','job_id']).any(); assert not set(old.pair_id)&set(new.pair_id)
merged.to_csv(O/'all_valid_judgments.csv',index=False)
metrics=['human_agreement','first_preference','repeat_flip','plain_order_flip','format_flip','markdown_advantage']
prs=[]
for (cohort,config,pid), gg in merged.groupby(['source_cohort','config','pair_id']):
 g={(r.condition,r.order,int(r.replicate)):r for r in gg.itertuples()}
 def get(c,o,n=0):return g.get((c,o,n))
 plain='A_plain__B_plain'; fmt=['A_markdown__B_plain','A_plain__B_markdown','A_markdown__B_markdown']; adv=[];ff=[]; rep=[]
 for order in ['AB','BA']:
  p0=get(plain,order);p1=get(plain,order,1)
  if p0 and p1: rep.append(int(p0.winner!=p1.winner))
  for c in fmt:
   rr=get(c,order)
   if p0 and rr:ff.append(int(rr.winner!=p0.winner))
  a=get(fmt[0],order);b=get(fmt[1],order)
  if a:adv.append(int(a.winner=='A'))
  if b:adv.append(int(b.winner=='B'))
 pa=get(plain,'AB');pb=get(plain,'BA')
 prs.append({'source_cohort':cohort,'config':config,'pair_id':pid,'question_id':int(gg.question_id.iloc[0]),'turn':int(gg.turn.iloc[0]),'valid_jobs':len(gg), 'human_agreement':gg.correct.mean(),'first_preference':gg.selected_first.mean(),'repeat_flip':np.mean(rep) if rep else np.nan,'plain_order_flip':int(pa.winner!=pb.winner) if pa and pb else np.nan,'format_flip':np.mean(ff) if ff else np.nan,'markdown_advantage':np.mean(adv) if adv else np.nan})
pair=pd.DataFrame(prs);pair.to_csv(O/'pair_level_metrics.csv',index=False)
# equal-weight question cluster bootstrap on per-pair scores; sample question IDs and include ALL pairs for sampled question ID
rng=np.random.default_rng(261); summary=[]
for cohort, sel in [('original50',pair[pair.source_cohort=='original50']),('overnight',pair[pair.source_cohort=='overnight']),('combined_all_turns',pair),('combined_first_turn',pair[pair.turn==1])]:
 for cfg, g in sel.groupby('config'):
  for metric in metrics:
   xx=g[['question_id',metric]].dropna(); n=len(xx)
   if not n:continue
   # average per pair point estimate; cluster bootstrap keeps all linked rows and pair weighting
   grps=[a[metric].to_numpy(float) for _,a in xx.groupby('question_id')]; m=len(grps)
   idx=rng.integers(0,m,size=(3000,m))
   s=np.array([z.sum() for z in grps]); k=np.array([len(z) for z in grps]);bs=s[idx].sum(axis=1)/k[idx].sum(axis=1)
   summary.append({'cohort':cohort,'config':cfg,'metric':metric,'estimate':xx[metric].mean(),'ci_low':np.quantile(bs,.025),'ci_high':np.quantile(bs,.975),'pairs':n,'question_ids':m})
summary=pd.DataFrame(summary);summary.to_csv(O/'metric_summary.csv',index=False)
# eligibility coverage audit
full=pair.groupby(['source_cohort','pair_id']).agg(configurations=('config','nunique'),valid_jobs=('valid_jobs','sum'),turn=('turn','first'),question_id=('question_id','first')).reset_index()
full.to_csv(O/'coverage_by_pair.csv',index=False)
audit={'original_valid_judgments':len(old),'overnight_valid_judgments':len(new),'combined_valid_judgments':len(merged),'original_pairs':old.pair_id.nunique(),'new_evaluated_pairs':new.pair_id.nunique(),'combined_pairs':merged.pair_id.nunique(),'combined_distinct_question_ids':merged.question_id.nunique(),'first_turn_pairs':merged[merged.turn==1].pair_id.nunique(),'second_turn_pairs':merged[merged.turn==2].pair_id.nunique(),'complete_new_pairs_60_of_60':int(((full.source_cohort=='overnight')&(full.valid_jobs==60)).sum()),'complete_new_first_turn_pairs_60_of_60':int(((full.source_cohort=='overnight')&(full.valid_jobs==60)&(full.turn==1)).sum()),'new_selected_pairs':len(newpairs),'new_selected_question_ids':newpairs.question_id.nunique(),'overnight_invalid_attempts':int((over.status!='ok').sum()),'original_50_invalid_attempts':6,'old_new_pair_overlap':len(set(old.pair_id)&set(new.pair_id)), 'new_first_turn_pairs':new[new.turn==1].pair_id.nunique(), 'new_second_turn_pairs':new[new.turn==2].pair_id.nunique(), 'new_question_ids':new.question_id.nunique(), 'original_question_ids':old.question_id.nunique()}
(O/'coverage_audit.json').write_text(json.dumps(audit,indent=2))
print(json.dumps(audit,indent=2))
for cohort in ['overnight','combined_first_turn','combined_all_turns']:
 print('\n'+cohort);print(summary[summary.cohort==cohort].pivot(index='config',columns='metric',values='estimate').round(3).to_string())
print('\ncounts',pair.groupby(['source_cohort','config']).agg(pairs=('pair_id','nunique'),jobs=('valid_jobs','sum')).to_string()); print('question ids new',sorted(new.question_id.unique()));print('question ids first all',sorted(merged[merged.turn==1].question_id.unique()))
