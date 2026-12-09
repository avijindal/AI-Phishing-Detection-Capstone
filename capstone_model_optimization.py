"""MSAI-699 Week 4: PhiUSIIL phishing classification and optimization.
Run: python capstone_model_optimization.py --csv PhiUSIIL_Phishing_URL_Dataset.csv
Or run without --csv to download using ucimlrepo (requires internet).
Dependencies: pandas numpy scikit-learn matplotlib shap ucimlrepo
"""
import argparse, json, time, warnings
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, precision_score,
    recall_score, f1_score, roc_auc_score, average_precision_score, confusion_matrix)
from sklearn.model_selection import GridSearchCV, train_test_split, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

SEED = 42
# Dataset-derived reputation/similarity scores intentionally excluded to reduce
# potentially unrealistic deployment signals; this is NOT proof of no leakage.
EXCLUDE = {'FILENAME', 'URL', 'Domain', 'Title', 'TLD', 'URLSimilarityIndex',
           'CharContinuationRate', 'TLDLegitimateProb', 'URLCharProb',
           'URLTitleMatchScore', 'DomainTitleMatchScore'}

class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Stateless numeric transformations, applied inside CV folds."""
    def fit(self, X, y=None): return self
    def transform(self, X):
        z = X.copy()
        if 'URLLength' in z:
            url = pd.to_numeric(z['URLLength'], errors='coerce').clip(lower=0)
            z['FE_log_URLLength'] = np.log1p(url)
            if 'DomainLength' in z:
                domain = pd.to_numeric(z['DomainLength'], errors='coerce').clip(lower=0)
                z['FE_domain_to_url_ratio'] = (domain / url.clip(lower=1)).clip(0, 1)
            if 'NoOfDigitsInURL' in z:
                digits = pd.to_numeric(z['NoOfDigitsInURL'], errors='coerce').clip(lower=0)
                z['FE_digit_density'] = (digits / url.clip(lower=1)).clip(0, 1)
            if 'NoOfOtherSpecialCharsInURL' in z:
                chars = pd.to_numeric(z['NoOfOtherSpecialCharsInURL'], errors='coerce').clip(lower=0)
                z['FE_special_character_density'] = (chars / url.clip(lower=1)).clip(0, 1)
        return z.replace([np.inf, -np.inf], np.nan)

def load_data(csv):
    if csv:
        df = pd.read_csv(csv, low_memory=False)
    else:
        try:
            from ucimlrepo import fetch_ucirepo
        except ImportError as e:
            raise RuntimeError('Install ucimlrepo or pass --csv to a local downloaded CSV') from e
        ds = fetch_ucirepo(id=967)
        df = pd.concat([ds.data.features.reset_index(drop=True),
                        ds.data.targets.reset_index(drop=True)], axis=1)
    label_col = next((c for c in df.columns if c.lower() == 'label'), None)
    if label_col is None: raise ValueError('Expected a Label column from original UCI PhiUSIIL CSV')
    orig = pd.to_numeric(df[label_col], errors='raise')
    if not set(orig.unique()).issubset({0, 1}): raise ValueError('Unexpected class labels')
    y = (orig == 0).astype(int)  # phishing=1; original dataset phishing=0
    # Never train on identifiers or raw free-form strings.
    X = df.drop(columns=[label_col]).drop(columns=list(EXCLUDE & set(df.columns)))
    X = X.select_dtypes(include='number').copy()
    if X.empty: raise ValueError('No numeric predictors remain')
    return X, y, df

def pipeline(model, features=False, scaled=False):
    steps = []
    if features: steps.append(('engineer', FeatureEngineer()))
    steps.append(('impute', SimpleImputer(strategy='median', keep_empty_features=True)))
    if scaled: steps.append(('scale', StandardScaler()))
    steps.append(('model', model))
    return Pipeline(steps)

def evaluate(name, fitted, X, y, training_seconds):
    tic=time.perf_counter()
    prob=fitted.predict_proba(X)[:, 1]
    seconds=time.perf_counter()-tic
    pred=(prob >= 0.5).astype(int)
    tn, fp, fn, tp=confusion_matrix(y, pred, labels=[0,1]).ravel()
    return {'experiment': name, 'accuracy': accuracy_score(y,pred),
            'balanced_accuracy':balanced_accuracy_score(y,pred),
            'precision':precision_score(y,pred,zero_division=0),
            'recall':recall_score(y,pred,zero_division=0),
            'f1':f1_score(y,pred,zero_division=0),
            'roc_auc':roc_auc_score(y,prob), 'pr_auc':average_precision_score(y,prob),
            'false_positive_rate':float(fp/(fp+tn)),
            'fp':int(fp),'fn':int(fn),'tp':int(tp),'tn':int(tn),
            'train_seconds':round(training_seconds,2),
            'prediction_ms_per_1000':round(seconds/len(X)*1e6,2)}

def explain_shap(model, X, out):
    """SHAP for tuned RF; works with preprocessed numeric matrix."""
    try:
        import shap
        pre = Pipeline(model.steps[:-1])
        sample = X.sample(n=min(60,len(X)), random_state=SEED)
        arr = pre.transform(sample)
        names = list(FeatureEngineer().transform(sample).columns)
        explainer = shap.TreeExplainer(model.named_steps['model'])
        vals = explainer.shap_values(arr)
        if isinstance(vals,list): values=vals[1]
        else:
            values=np.asarray(vals)
            if values.ndim==3: values=values[:,:,1]
        values=np.asarray(values)
        scores=np.abs(values).mean(axis=0)
        ranking=pd.DataFrame({'feature':names, 'mean_absolute_SHAP':scores}).sort_values('mean_absolute_SHAP',ascending=False)
        ranking.to_csv(out/'shap_feature_importance.csv',index=False)
        top=ranking.head(12).iloc[::-1]
        fig,ax=plt.subplots(figsize=(9,5.5)); ax.barh(top['feature'],top['mean_absolute_SHAP'])
        ax.set_xlabel('Mean absolute SHAP value (phishing prediction)')
        ax.set_title('Tuned Random Forest: global explanations')
        fig.tight_layout();fig.savefig(out/'shap_importance.png',dpi=160);plt.close(fig)
        print('SHAP completed. Top contributing features:')
        print(ranking.head(10).to_string(index=False))
        return True
    except Exception as e:
        print('SHAP could not be generated:',str(e))
        print('Model experiments are still valid; install a compatible SHAP version and rerun.')
        return False

def main():
    a=argparse.ArgumentParser();a.add_argument('--csv',default=None);a.add_argument('--out',default='optimization_results');a.add_argument('--tune-size',type=int,default=40000)
    args=a.parse_args();out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    X,y,raw=load_data(args.csv)
    print('Loaded:',len(X),'records;',len(X.columns),'numeric predictors. Phishing rate:',round(y.mean(),4))
    print('Excluded predictors:',sorted(EXCLUDE & set(raw.columns)))
    print('Repeated URLs:',int(raw['URL'].duplicated().sum()) if 'URL' in raw else 'URL field unavailable')
    Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=0.20,random_state=SEED,stratify=y)
    # Grid search uses a stratified training-only subset for reasonable notebook runtime.
    if len(Xtr)>args.tune_size:
        Xt,_,yt,_=train_test_split(Xtr,ytr,train_size=args.tune_size,stratify=ytr,random_state=SEED)
    else: Xt,yt=Xtr,ytr
    cv=StratifiedKFold(n_splits=3,shuffle=True,random_state=SEED)
    configs=[
      ('Logistic Regression baseline', pipeline(LogisticRegression(max_iter=1500,random_state=SEED),scaled=True),None),
      ('Random Forest baseline',pipeline(RandomForestClassifier(n_estimators=100,max_depth=12,min_samples_leaf=2,n_jobs=-1,random_state=SEED)),None),
      ('Logistic Regression tuned + engineered',pipeline(LogisticRegression(max_iter=1500,random_state=SEED),features=True,scaled=True),{'model__C':[0.1,1,10],'model__class_weight':[None,'balanced']}),
      ('Random Forest tuned + engineered',pipeline(RandomForestClassifier(n_jobs=-1,random_state=SEED),features=True),{'model__n_estimators':[100,200],'model__max_depth':[12,20],'model__min_samples_leaf':[1,3]})
    ]
    results=[];fitted_models={};tuning={}
    for name,pipe,grid in configs:
        print('\nRunning:',name,flush=True);start=time.perf_counter()
        if grid:
            search=GridSearchCV(pipe,grid,scoring='f1',cv=cv,n_jobs=-1,refit=True,error_score='raise')
            search.fit(Xt,yt)
            print('Best CV F1:',round(search.best_score_,4),'parameters:',search.best_params_)
            pipe=search.best_estimator_; tuning[name]={'best_cv_f1':float(search.best_score_), 'params':search.best_params_}
        pipe.fit(Xtr,ytr)
        train_s=time.perf_counter()-start
        fitted_models[name]=pipe
        result=evaluate(name,pipe,Xte,yte,train_s)
        results.append(result)
        print(pd.DataFrame([result]).round(4).to_string(index=False))
    df=pd.DataFrame(results)
    df.to_csv(out/'experiment_metrics.csv',index=False)
    (out/'tuning_parameters.json').write_text(json.dumps(tuning,indent=2))
    shap_ok=explain_shap(fitted_models['Random Forest tuned + engineered'],Xte,out)
    # Measured differences between tuned and matching baseline; no invented results.
    summary=[]
    for kind in ['Logistic Regression','Random Forest']:
        b=df.loc[df.experiment==kind+' baseline'].iloc[0]
        t=df.loc[df.experiment==kind+' tuned + engineered'].iloc[0]
        summary.append(f"{kind}: F1 {b.f1:.4f} -> {t.f1:.4f} (delta {t.f1-b.f1:+.4f}); "
                       f"recall {b.recall:.4f} -> {t.recall:.4f}; false-positive rate {b.false_positive_rate:.4f} -> {t.false_positive_rate:.4f}.")
    (out/'report_ready_summary.txt').write_text('\n'.join(summary)+'\nSHAP completed: '+str(shap_ok)+'\n')
    print('\nSaved results to',out.resolve());print('\n'.join(summary))
    print('Interpretation: same held-out test partition across all four comparisons; tune only on training data.')
    print('LIMITATION: Random split may share domains between train and test; validate by domain before production claims.')

if __name__=='__main__':main()
