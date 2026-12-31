"""Compare a full run with selected Release 4.0 manuscript and replication values."""
from pathlib import Path
import math, csv, json, argparse

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run",type=Path,help="Analysis output directory")
    args = p.parse_args()
    meta = json.loads((args.run / "run.json").read_text(encoding="utf8"))
    if meta['quick'] or [meta[k] for k in ('imputations','bootstraps','recodings')] != [20,1000,100]:
        p.error("Run the full analysis before verifying results.")
    checks, failures = [], []
    def rows(name):
        with (args.run/'tables'/(name+'.csv')).open(newline='',encoding='utf-8-sig') as f:
            return list(csv.DictReader(f))
    def check(name, value, expected, tol=1e-5):
        checks.append(name)
        if not math.isclose(float(value), expected, rel_tol=0, abs_tol=tol):
            failures.append(f'{name} expected {expected}, found {value}')
    for field,expected in {'none':692,'persisted':208,'remitted':184,'onset':151,'escalated':119}.items():
        check(field, rows('06_course_counts')[0][field], expected)
    a = rows('07_h3_asymmetry')[0]
    for key,val in dict(n=1273,n_onset_grp=793,n_recovery_grp=480,OR_onset=.504156,OR_nonrecovery=.847845,
                        ratio=1.681711,ratio_lo=1.223669,ratio_hi=2.311208,p_interaction=.001354).items():
        check('Pooled model '+key,a[key],val)
    for key,val in dict(classifiable=1354,incomplete=18,all_missing=6,behaviour_without_ideation=4).items():
        check(key,rows('08e_availability')[0][key],val)
    for label, n, est, lo, hi in [('Complete behaviour items',1256,1.660473,1.206779,2.284734),
                                   ('Ideation only',1273,1.674516,1.217889,2.302346)]:
        r = next(r for r in rows('08d_behaviour') if r['analysis']==label)
        for field,val in dict(n=n,ratio=est,ratio_lo=lo,ratio_hi=hi).items():
            check(label+' '+field,r[field],val)
    sens = rows('08_h3_sensitivity')
    check('Medication',next(r['ratio'] for r in sens if r['check'].startswith('adjusted for medication')),1.673154)
    check('Leave-one-out runs',sum(r['check'].startswith('resource score without ') for r in sens),6)
    for label,val in [('onset',1.540273),('recovery',.709261)]:
        check('Adversity '+label,next(r['est'] for r in rows('05_h2_load_course') if r['outcome'].startswith(label)),val)
    for key,expected in [('onset',797),('recovery',482)]:
        check('Quintile total '+key,sum(int(r['n']) for r in rows('09_h2_absolute_risk')
              if r['outcome']==key and r['split']=='resource fifth'),expected)
    base = [r for r in rows('03_h1_specificity') if r['sample']=='all']
    for label,n,est in [('suicide (current ideation)',1532,.159882),('suicide (lifetime)',1535,.016514),
                        ('depression',1529,.234892)]:
        r=next(r for r in base if r['pair']==label+' vs functional')
        check('n '+label,r['n'],n)
        check('Pearson '+label,r['est'],est)
    m=next(r for r in base if r['test'].startswith('H1 primary contrast'))
    for key,val in dict(n=1527,z=-2.671551,p=.007550).items():
        check('Dependent correlation comparison '+key,m[key],val)
    robust=rows('03b_h1_robustness')
    d=next(r for r in robust if r['pair'].startswith('contrast:'))
    for key,val in dict(est=-.084918,lo=-.138416,hi=-.033259,p=.002).items():
        check('Ordinal contrast '+key,d[key],val,.0001)
    check('Matched depression',next(r['est'] for r in robust if r['analysis'].endswith('probability-scale residuals')),.255622,.0001)
    post=[r for r in rows('04_h1_correlates') if r['outcome'].startswith('suicide-specific') and r['predictor']!='resource_score']
    check('Supplementary Figure S1 tests',len(post),9)
    check('Adjusted q below .05',sum(float(r['q_fdr'])<.05 for r in post),2)
    for key,val in [('iq',.064731),('pleasure_anticipatory',.061317)]:
        r=next(r for r in post if r['predictor']==key)
        check('S1 '+key,r['est'],val)
        check('S1 q '+key,r['q_fdr'],.039792)
    for key,beta,odds in [('perceived stress',.121926,2.001546),('depression',.194665,2.497137),('anxiety',.121340,1.721679)]:
        within=[r for r in rows('10_h4_state') if r['effect']=='within-person' and r['predictor']==key]
        for model,expected in [('linear',beta),('GEE',odds)]:
            check('Within-person '+key+' '+model,next(r['est'] for r in within if r['model'].startswith(model)),expected,.0001)
    check('History OR',next(r['est'] for r in rows('11_h5_history') if r['group']=='past vs never'),2.983738)
    check('Retention IQ',next(r['est'] for r in rows('17_attrition') if r['term'].endswith(': iq')),1.425424)
    # Check imputed results at manuscript precision. Surface any discrepancy explicitly.
    for file,expected in [('08b_h3_imputation',(1.46,1.07,1.99)),('08c_h3_imputation_binary',(1.64,1.20,2.24))]:
        r=next(r for r in rows(file) if r['term'].startswith('ratio of ORs'))
        check(file+' N',r['n'],1647)
        check(file+' imputations',r['imputations'],20)
        for field,val in zip(('est','lo','hi'),expected):
            check(file+' '+field,r[field],val,.005)
    print(f'{len(checks)-len(failures)} of {len(checks)} numerical checks passed.')
    if failures:
        print('\n'.join(failures))
        raise SystemExit('Review the input release, software versions and README before interpreting discrepancies.')
    print('All selected estimates agree with the documented targets.')
if __name__=='__main__':
    main()
