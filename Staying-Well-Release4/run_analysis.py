"""AMP SCZ 4.0. Use --help for options. Writes aggregate data only."""
from pathlib import Path
import argparse, json, os, sys, time, platform
from importlib.metadata import version
for name in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[name]="1"
import pandas as pd
import numpy as np
from amp_resilience import data, scores, analyses as an, config as cfg

INPUTS = """ndar_subject01 cssrs01 clgry01 pss01 oasis01 ampscz_psychs01 gfs01 sri01
ampscz_pps01 ampscz_dim01 ampscz_nsipr01 socdem01 ampscz_iqa01 penncnb01 medhi01""".split()

def behaviour(S):
    valid=S[S.grp.notna()]
    checks=[("Complete behaviour items",S[S.beh_missing==0]),
            ("Ideation only",S.assign(poor=(S.m2_sev>0).astype(float)))]
    models=pd.DataFrame([dict(analysis=k, **an.asymmetry_model(d,"resource_score")) for k,d in checks])
    counts=pd.DataFrame([dict(classifiable=len(valid), incomplete=int((valid.beh_missing>0).sum()),
              all_missing=int((valid.beh_missing==5).sum()),
              behaviour_without_ideation=int(((valid.m2_beh==1)&(valid.m2_sev==0)).sum()))])
    return models,counts

def audit_sort(folder,P,S):
    # Recreate the older, non-stable visit sort used for the two additional checks.
    legacy=data.other_clinical(data.NDA(folder),sort_kind="quicksort").set_index("subjectkey").pos
    alt=scores.build_sample(P.assign(pos=P.subjectkey.map(legacy)))
    old=behaviour(alt)[0]
    old["different_psychs_scores"]=int((S.pos.fillna(-1)!=alt.pos.fillna(-1)).sum())
    return old

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data",type=Path,help="Directory of the 15 original NDA tab-delimited tables")
    parser.add_argument("output",type=Path,help="New output directory, separate from data")
    parser.add_argument("--quick",action="store_true",help="Smoke test only (2 imputations, 5 bootstrap samples, 3 recodings)")
    parser.add_argument("--reference-ordinal",action="store_true",help="Use the original slower statsmodels ordinal engine instead of the analytic-gradient implementation")
    args=parser.parse_args()
    absent=[f+".txt" for f in INPUTS if not (args.data/(f+".txt")).is_file()]
    if absent:parser.error("Missing input files: "+", ".join(absent))
    if args.output.resolve().is_relative_to(args.data.resolve()):parser.error("Keep output separate from data")
    tables=args.output/"tables"
    tables.mkdir(parents=True, exist_ok=False)
    meta=dict(python=platform.python_version(),packages={n:version(n) for n in
       ["numpy","pandas","scipy","statsmodels","scikit-learn"]}, seed=cfg.SEED,
       imputations=2 if args.quick else cfg.N_IMPUTATIONS, bootstraps=5 if args.quick else 1000,
       recodings=3 if args.quick else 100, quick=args.quick,
       ordinal="statsmodels" if args.reference_ordinal else "analytic gradient")
    start=time.time()
    print(json.dumps(meta,indent=2),flush=True)
    P,L=data.build(args.data)
    S=scores.build_sample(P)
    if not P.subjectkey.is_unique or not L.set_index(["subjectkey","visit"]).index.is_unique:
        raise ValueError("Duplicate participant or participant-visit records after processing")
    if len(S)!=1651 or S.pm_sev.count()!=1647 or S.course.count()!=1354:
        raise ValueError("Baseline or follow-up counts differ from the Release 4.0 manuscript. Check the release and input tables.")
    def save(name,df):
        df.to_csv(tables/(name+".csv"),index=False)
        print(name, len(df), "rows",round(time.time()-start,1),"seconds elapsed",flush=True)
    save("01_sample_flow",an.sample_flow(P,S))
    save("02_table1",an.table1(P,S))
    save("03_h1_specificity",an.h1_specificity(S))
    save("04_h1_correlates",an.h1_correlates(S))
    save("05_h2_load_course",an.load_course(S))
    save("06_course_counts",an.course_counts(S))
    save("07_h3_asymmetry",an.h3_asymmetry(S))
    save("08_h3_sensitivity",an.h3_sensitivity(S))
    checks,counts=behaviour(S)
    save("08d_behaviour",checks)
    save("08e_availability",counts)
    save("audit_legacy_visit_sort",audit_sort(args.data,P,S))
    save("09_h2_absolute_risk",an.h2_absolute_risk(S))
    save("10_h4_state",an.h4_state(S,L))
    save("11_h5_history",an.h5_history(S))
    save("14_cognition",an.cognition(S))
    save("17_attrition",an.attrition(S))
    if not args.reference_ordinal:
        from amp_resilience.ordinal_fast import residuals
        an._psr_ordinal=residuals
    save("03b_h1_robustness",an.h1_robustness(S,n_boot=meta["bootstraps"],n_match=meta["recodings"]))
    save("08b_h3_imputation",an.h3_imputation(S,m_imp=meta["imputations"]))
    save("08c_h3_imputation_binary",an.h3_imputation_binary(S,m_imp=meta["imputations"]))
    (args.output/"run.json").write_text(json.dumps(meta,indent=2),encoding="utf8")
    print("Smoke test only. Do not report these results." if args.quick else "Analysis complete.")
if __name__=="__main__":
    main()
