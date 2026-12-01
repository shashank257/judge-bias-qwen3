#!/usr/bin/env python3
"""Construct transparent length-only (word-count) baseline. No GPU needed."""
import argparse,re,pathlib,json
import pandas as pd
p=argparse.ArgumentParser();p.add_argument('--judgments',required=True);p.add_argument('--original-pairs',required=True);p.add_argument('--extension-pairs',required=True);p.add_argument('--output',default='length_only_predictions.csv');args=p.parse_args()
d=pd.read_csv(args.judgments,dtype={'pair_id':str,'job_id':str});old=pd.read_csv(args.original_pairs,dtype={'pair_id':str});new=pd.read_csv(args.extension_pairs,dtype={'pair_id':str});pairs=pd.concat([old,new],ignore_index=True).drop_duplicates('pair_id')
assert pairs.pair_id.nunique()==len(pairs)
rx=re.compile(r'\S+')
pairs['len_a_words']=pairs.answer_a_plain.fillna('').map(lambda x:len(rx.findall(x)));pairs['len_b_words']=pairs.answer_b_plain.fillna('').map(lambda x:len(rx.findall(x)))
pairs['baseline_winner']=pairs.apply(lambda r: 'A' if r.len_a_words>r.len_b_words else ('B' if r.len_b_words>r.len_a_words else 'TIE'),axis=1)
assert d.pair_id.isin(set(pairs.pair_id)).all()
out=d[['config','job_id','pair_id']].merge(pairs[['pair_id','len_a_words','len_b_words','baseline_winner']],on='pair_id',validate='many_to_one'); tie=out.baseline_winner.eq('TIE');out=out[~tie].copy();out.to_csv(args.output,index=False)
print(json.dumps({'judgment_rows':len(d),'baseline_rows':len(out),'excluded_tie_rows':int(tie.sum()),'tied_pair_ids':sorted(set(d.pair_id)&set(pairs[pairs.baseline_winner=='TIE'].pair_id)),'baseline_definition':'Pick answer with more whitespace-delimited words in plain text; exclude exact ties.'},indent=2))
