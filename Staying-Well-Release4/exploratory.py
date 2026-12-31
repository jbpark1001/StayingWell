"""Optional post hoc checks outside the main manuscript. Outputs are aggregate only."""
import argparse
from pathlib import Path
from itertools import combinations
from run_analysis import data, scores, an, cfg, pd
from statsmodels.stats.multitest import multipletests

def specifications(S):
    # Every component is oriented in the favourable direction before averaging.
    labels = ['Less emotional loneliness','Less social loneliness','Greater anticipatory pleasure',
              'Better sleep','Less asociality','Milder positive symptoms']
    Z = pd.DataFrame({k:sign*scores.z(S[k]) for k,sign in cfg.RESOURCE_ITEMS.items()})
    cols = ['poor','grp','sev_rec','network','age','female','load3','resource_score']
    ref = S[cols].dropna().index
    if len(ref)!=1273:
        raise ValueError('Unexpected common sample size.')
    rows = []
    for size in range(1,7):
        for ids in combinations(range(6),size):
            F=S.assign(candidate=Z.iloc[:,list(ids)].mean(axis=1,skipna=False))
            for sample,base in [('Common',F.loc[ref]),('Available',F)]:
                rows.append(dict(sample=sample,size=size,code=''.join(str(i+1) for i in ids),
                            components=' + '.join(labels[i] for i in ids),**an.asymmetry_model(base,'candidate')))
    R=pd.DataFrame(rows)
    for _,B in R.groupby('sample'):
        for T in [B[B['size']==1],B[B['size'].between(2,5)]]:
            for term in ['interaction','onset','nonrecovery']:
                R.loc[T.index,'q_'+term]=multipletests(T['p_'+term],method='fdr_bh')[1]
    return R

def additions(S,old_dir):
    old=data.NDA(old_dir)('ndar_subject01.txt')
    def unseen(col):
        ids=S[col].str.strip().str.upper()
        if ids.isna().any() or (ids=='').any():
            raise ValueError('Missing identifiers in the current release.')
        return ~ids.isin(old[col].str.strip().str.upper())
    new=unseen('subjectkey')
    if not new.equals(unseen('src_subject_id')):
        raise ValueError('Release membership disagrees between identifiers.')
    smaller=S[new].copy()
    smaller['load3']=scores.composite(smaller,cfg.LOAD_ITEMS)
    smaller['resource_score']=pd.concat([sign*scores.z(smaller[k]) for k,sign in cfg.RESOURCE_ITEMS.items()],
                                        axis=1).mean(axis=1,skipna=False)
    rows=[]
    for name,frame in [('Full Release 4',S),('New participants only',smaller),
                       ('New with full baseline scaling',S[new]),('Previously enrolled with full scaling',S[~new])]:
        rows.append(dict(sample=name,eligible=len(frame),classifiable=frame.course.count(),
                         **an.asymmetry_model(frame,'resource_score')))
    return pd.DataFrame(rows)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data',type=Path,help='Release 4.0 input folder')
    parser.add_argument('output',type=Path,help='New output directory')
    parser.add_argument('--compare-release3',type=Path,help='Optional folder containing Release 3.0 ndar_subject01.txt')
    args=parser.parse_args()
    for source in (args.data,args.compare_release3):
        if source and args.output.resolve().is_relative_to(source.resolve()):
            parser.error('Keep output separate from input data.')
    P,_=data.build(args.data)
    S=scores.build_sample(P)
    R=specifications(S)
    args.output.mkdir(parents=True,exist_ok=False)
    R.to_csv(args.output/'exploratory_components.csv',index=False)
    print('Wrote 63 component specifications in two samples.')
    if args.compare_release3:
        A=additions(S,args.compare_release3)
        A.to_csv(args.output/'exploratory_release_membership.csv',index=False)
        print('Wrote four release-membership models.')

if __name__=='__main__':
    main()
