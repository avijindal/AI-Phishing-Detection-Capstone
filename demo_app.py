"""Week 8 local stakeholder demonstration. Runs only on locally generated model artifacts."""
from pathlib import Path
import joblib
import pandas as pd
import numpy as np
import streamlit as st

st.set_page_config(page_title='Phishing Detection | MSAI-699', page_icon='🛡️', layout='wide')
st.title('🛡️ Explainable AI for Phishing Website Detection')
st.caption('Week 8 capstone demonstration | Avinash Jindal | University of the Cumberlands')
st.info('Local research demonstration — not a live URL scanner, browser extension, or production security control.')

base = Path(__file__).resolve().parent
assets = base/'demo_assets'
model_file = assets/'phishing_random_forest_demo.joblib'
example_file = assets/'heldout_examples_numeric_only.csv'
if not model_file.exists() or not example_file.exists():
    st.error('Demo model assets are not available yet. Run prepare_demo.py using the original PhiUSIIL CSV first.')
    st.code('python prepare_demo.py --csv PhiUSIIL_Phishing_URL_Dataset.csv')
    st.stop()

@st.cache_resource
def load_model():
    return joblib.load(model_file)

bundle = load_model()
model = bundle['model']
features = bundle['features']
metrics = bundle['metadata']
examples = pd.read_csv(example_file)

with st.sidebar:
    st.subheader('Model information')
    st.write('**Model:** Random Forest with engineered numeric features')
    st.write('**Positive class:** phishing = 1')
    st.write('**Decision threshold:** 0.50')
    st.write('**Input features:**', len(features))
    st.caption('The model is trained on extracted numeric URL/webpage characteristics. Pasting a URL alone is not enough to make a valid prediction.')
    st.warning('Load only trusted model files created by the included preparation script. Joblib deserialization is unsafe for untrusted files.')

st.subheader('Measured evaluation — this locally trained model')
a, b, c, d = st.columns(4)
a.metric('Accuracy', f"{metrics['accuracy']*100:.4f}%")
b.metric('Recall', f"{metrics['recall']*100:.4f}%")
c.metric('False negatives', metrics['fn'])
d.metric('False positives', metrics['fp'])
st.caption(f"Held-out records: {metrics['test_rows']:,}; training records: {metrics['train_rows']:,}. These are calculated on your computer, not preset scores.")

st.divider()
st.subheader('Live model inference')
st.write('Choose an authentic held-out test record. The interface sends its numeric feature vector to the locally trained classifier. The true label is shown only for evaluation.')
chosen = st.selectbox('Choose demonstration record', examples['example_id'].tolist(),
                      format_func=lambda key: f"{key} — {examples.loc[examples.example_id.eq(key), 'case_type'].iloc[0]}")
selected = examples.loc[examples.example_id.eq(chosen)].iloc[0]
X_one = pd.DataFrame([{k: selected[k] for k in features}], columns=features)
if st.button('🔎 Run model prediction', type='primary'):
    p = float(model.predict_proba(X_one)[0, 1])
    prediction = int(p >= .5)
    actual = int(selected['actual_phishing'])
    left, right = st.columns(2)
    with left:
        st.metric('Predicted class', 'PHISHING' if prediction else 'LEGITIMATE')
        st.metric('Phishing probability', f'{p*100:.2f}%')
        st.progress(min(max(p, 0.0), 1.0))
    with right:
        st.metric('True class (held-out label)', 'PHISHING' if actual else 'LEGITIMATE')
        if prediction == actual:
            st.success('Correct classification on this held-out record')
        else:
            st.error('Classification error — useful for debugging')
    st.caption('This probability is a model output, not proof the site is malicious or safe.')

with st.expander('Inspect input features used for prediction'):
    st.dataframe(pd.DataFrame({'feature':features, 'value':[selected[k] for k in features]}), hide_index=True)

with st.expander('How this connects to the Week 6 findings'):
    st.write('The model uses the same dataset-processing and Random Forest specification used in the Week 6 testing workflow. The demo script retrains it with the same stratified random split and seed. If a separate tuned-parameter file is supplied, it uses those parameters. The live demonstration scores genuine held-out numeric records, including examples of correct predictions and mistakes.')
    st.write('Domain-disjoint sensitivity and cross-validation were evaluated separately in Week 6. This particular demo uses the fixed random-split held-out records, not the domain-disjoint partition.')

st.divider()
st.caption('Privacy: example files exclude complete URLs, domain names, and page titles. Do not use this research interface to make real blocking decisions.')
