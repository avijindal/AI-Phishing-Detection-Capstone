#!/usr/bin/env python3
"""Week 6 reproducible testing for MSAI-699 Phishing Detection.
Run from same folder as Week 4 script and UCI CSV:
 python week6_model_testing.py --csv PhiUSIIL_Phishing_URL_Dataset.csv
Requires pandas numpy scikit-learn matplotlib and capstone_model_optimization.py.
This script does not modify original source data or train on held-out test labels.
"""
import argparse, json, time, platform, sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate, GroupShuffleSplit
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, average_precision_score
from sklearn.base import clone
import sklearn
from capstone_model_optimization import load_data, pipeline, SEED


def scores(y, probability, threshold=.50):
    predicted=(np.asarray(probability)>=threshold).astype(int)
    tn,fp,fn,tp=confusion_matrix(y,predicted,labels=[0,1]).ravel()
    return dict(accuracy=accuracy_score(y,predicted), precision=precision_score(y,predicted,zero_division=0),
                recall=recall_score(y,predicted,zero_division=0),f1=f1_score(y,predicted,zero_division=0),
                roc_auc=roc_auc_score(y,probability) if len(np.unique(y))==2 else np.nan,
                pr_auc=average_precision_score(y,probability) if len(np.unique(y))==2 else np.nan,
                false_positive_rate=fp/max(1,fp+tn),false_negative_rate=fn/max(1,fn+tp),
                tn=int(tn),fp=int(fp),fn=int(fn),tp=int(tp), threshold=threshold)

def validation_models(tuning_file):
    params={}
    if Path(tuning_file).exists():
        raw=json.loads(Path(tuning_file).read_text(encoding='utf-8'))
        params=raw.get('Random Forest tuned + engineered',{}).get('params',{})
    # Default is same configuration used in Week 4 baseline if tuning is unavailable.
    baseline=pipeline(LogisticRegression(max_iter=1500,random_state=SEED),scaled=True)
    forest=pipeline(RandomForestClassifier(n_estimators=100,max_depth=12,min_samples_leaf=2,n_jobs=-1,random_state=SEED),features=True)
    if params: forest.set_params(**params)
    return {'Logistic Regression baseline':baseline, 'Random Forest engineered':forest},params

def domain_sensitivity(X,y,raw,model,out):
    if 'Domain' not in raw.columns:
        return {'status':'skipped','reason':'Domain column unavailable'}
    groups=raw['Domain'].fillna('missing').astype(str).str.lower().str.strip().reset_index(drop=True)
    # Distinct domain strings in train and validation; not a guarantee of independent ownership/website families.
    splitter=GroupShuffleSplit(n_splits=1,test_size=.2,random_state=SEED)
    ia,ib=next(splitter.split(X,y,groups=groups))
    if len(np.unique(y.iloc[ia]))<2 or len(np.unique(y.iloc[ib]))<2:
        return {'status':'skipped','reason':'One class missing from grouped partition'}
    fitted=clone(model).fit(X.iloc[ia],y.iloc[ia])
    p=fitted.predict_proba(X.iloc[ib])[:,1]
    outrow={'evaluation':'domain_disjoint_sensitivity','train_rows':len(ia),'test_rows':len(ib),
            'train_unique_domains':int(groups.iloc[ia].nunique()),'test_unique_domains':int(groups.iloc[ib].nunique()),
            'overlap_domains':len(set(groups.iloc[ia]) & set(groups.iloc[ib]))}
    outrow.update(scores(y.iloc[ib],p))
    pd.DataFrame([outrow]).to_csv(out/'domain_sensitivity.csv',index=False)
    return {'status':'completed',**outrow}

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--csv',required=True)
    parser.add_argument('--out',default='week6_results')
    parser.add_argument('--cv-size',type=int,default=30000,help='training-only stratified sample for 3-fold CV')
    parser.add_argument('--tuning-file',default='optimization_results/tuning_parameters.json')
    args=parser.parse_args()
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    X,y,raw=load_data(args.csv)
    print(f'Loaded {len(X):,} rows; positive class = phishing (1); {len(X.columns)} predictors')
    if raw['URL'].notna().any() if 'URL' in raw else False:
        dupe=int(raw['URL'].duplicated().sum())
    else:dupe=None
    Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.20,random_state=SEED,stratify=y)
    if len(Xtr)>args.cv_size:
        Xcv,_,ycv,_=train_test_split(Xtr,ytr,train_size=args.cv_size,random_state=SEED,stratify=ytr)
    else:Xcv,ycv=Xtr,ytr
    models,params=validation_models(args.tuning_file)
    cv=StratifiedKFold(n_splits=3,shuffle=True,random_state=SEED)
    cv_rows=[];test_rows=[];final_models={}
    for name,model in models.items():
        print('Cross-validating:',name,flush=True)
        start=time.perf_counter()
        val=cross_validate(model,Xcv,ycv,cv=cv,scoring={'f1':'f1','recall':'recall','precision':'precision','accuracy':'accuracy','roc_auc':'roc_auc'},n_jobs=1,error_score='raise')
        for fold in range(len(val['test_f1'])):
            cv_rows.append(dict(model=name,fold=fold+1,accuracy=float(val['test_accuracy'][fold]),
                                precision=float(val['test_precision'][fold]),recall=float(val['test_recall'][fold]),
                                f1=float(val['test_f1'][fold]),roc_auc=float(val['test_roc_auc'][fold])))
        fit=clone(model).fit(Xtr,ytr)
        training_seconds=time.perf_counter()-start
        t0=time.perf_counter();prob=fit.predict_proba(Xte)[:,1];inference_ms=(time.perf_counter()-t0)/len(Xte)*1000
        row=dict(model=name,training_and_cv_seconds=round(training_seconds,2),inference_ms_per_record=round(inference_ms,5),**scores(yte,prob))
        test_rows.append(row);final_models[name]=(fit,prob)
        print(pd.DataFrame([row]).round(4).to_string(index=False))
    pd.DataFrame(cv_rows).to_csv(out/'cross_validation_folds.csv',index=False)
    test_df=pd.DataFrame(test_rows);test_df.to_csv(out/'heldout_test_metrics.csv',index=False)
    # Review model mistakes on the same held-out test partition. Never export raw URLs/domains.
    chosen='Random Forest engineered'
    fitted,p=final_models[chosen]
    pred=(p>=.50).astype(int)
    audit=pd.DataFrame({'row_index':Xte.index,'actual_phishing':yte.to_numpy(),
                        'predicted_phishing':pred,'phishing_probability':p})
    audit['error_type']=np.select([(audit.actual_phishing==1)&(audit.predicted_phishing==0),
                                   (audit.actual_phishing==0)&(audit.predicted_phishing==1)],
                                   ['false_negative','false_positive'],default='correct')
    # Only numeric features and scores are exported: no complete URLs, titles, or domain identifiers.
    for key in ['IsHTTPS','URLLength','DomainLength','NoOfDigitsInURL']:
        if key in Xte.columns:audit[key]=Xte[key].to_numpy()
    audit[audit.error_type!='correct'].sort_values('phishing_probability').to_csv(out/'error_cases_no_urls.csv',index=False)
    subgroup=[]
    if 'IsHTTPS' in audit:
        for group,value in audit.groupby('IsHTTPS',dropna=False):
            if len(value)>=30 and value.actual_phishing.nunique()==2:
                metric=scores(value.actual_phishing,value.phishing_probability)
                subgroup.append(dict(subgroup='IsHTTPS',value=str(group),count=len(value),**metric))
    if 'URLLength' in audit:
        bins=pd.qcut(audit['URLLength'],q=4,duplicates='drop')
        for group,value in audit.groupby(bins,observed=True):
            if len(value)>=30 and value.actual_phishing.nunique()==2:
                metric=scores(value.actual_phishing,value.phishing_probability)
                subgroup.append(dict(subgroup='URLLength quartile',value=str(group),count=len(value),**metric))
    pd.DataFrame(subgroup).to_csv(out/'technical_subgroup_errors.csv',index=False)
    sweep=[dict(**scores(yte,p,thr)) for thr in [.30,.40,.50,.60,.70]]
    pd.DataFrame(sweep).to_csv(out/'threshold_sensitivity_descriptive.csv',index=False)
    # Domain-disjoint evaluation is a separate, more demanding sensitivity test.
    domain=domain_sensitivity(X,y,raw,models[chosen],out)
    metadata=dict(seed=SEED,input_csv=str(Path(args.csv).name),n_rows=len(X),predictor_count=len(X.columns),
                  test_fraction=.2,cv_sample_rows=len(Xcv),cv_folds=3,random_split_stratified=True,
                  python=sys.version.split()[0],scikit_learn=sklearn.__version__,pandas=pd.__version__,
                  numpy=np.__version__,machine=platform.system(),positive_label='phishing=1',
                  duplicate_url_records=dupe,selected_rf_parameters=params,
                  caveats=['Threshold sensitivity uses test labels for descriptive analysis only; do not choose operating threshold from test set.',
                           'Technical subgroups are not demographic fairness groups.',
                           'Domain-disjoint holdout is separate from original random split.'])
    (out/'run_metadata.json').write_text(json.dumps(metadata,indent=2,default=str),encoding='utf-8')
    means=pd.DataFrame(cv_rows).groupby('model')[['accuracy','precision','recall','f1','roc_auc']].agg(['mean','std']).round(4)
    summary=f'''MSAI-699 Week 6: measured evaluation results\n\nTraining-only 3-fold cross-validation (mean/std):\n{means.to_string()}\n\n20% untouched held-out test comparison (threshold 0.50):\n{test_df.round(4).to_string(index=False)}\n\nDomain-disjoint sensitivity test: {json.dumps(domain,default=str)}\n\nReview technical_subgroup_errors.csv and error_cases_no_urls.csv for error analysis.\nNo model is production-ready solely from these tests.\n'''
    (out/'report_ready_results.txt').write_text(summary,encoding='utf-8')
    print('\n'+summary+'\nResults:',out.resolve())

if __name__=='__main__':main()
