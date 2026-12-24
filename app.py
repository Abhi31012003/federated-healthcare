import json
from pathlib import Path
import matplotlib, numpy as np, pandas as pd, streamlit as st, torch
from PIL import Image
from model import CNN, CLASSES, prepare, gradcam, occlusion

st.set_page_config(page_title='FL Healthcare', page_icon='🧠', layout='wide')

ROOT = Path(__file__).parent
MODELS = {'Central': 'central', 'IID FedAvg': 'iid', 'Non-IID FedAvg': 'noniid'}

@st.cache_resource
def load_model(name):
    model = CNN()
    model.load_state_dict(torch.load(ROOT / 'models' / f'{name}.pt', map_location='cpu'))
    return model.eval()

def overlay(image, heat):
    img = np.array(image.convert('RGB').resize((128, 128))) / 255
    return np.clip(0.6 * img + 0.4 * matplotlib.colormaps['jet'](heat)[..., :3], 0, 1)

st.markdown("""
<div style="padding:24px;border-radius:16px;margin-bottom:20px;
            background:linear-gradient(90deg,#0f766e,#1d4ed8);color:white">
  <h1 style="color:white;margin:0">🧠 Federated Learning for Healthcare</h1>
  <p style="margin:0">Brain MRI classification with Explainable AI · Academic prototype, not for diagnosis</p>
</div>
""", unsafe_allow_html=True)

page = st.sidebar.radio('Navigation', ['🔍 Predict and Explain', '🏥 Hospitals', '📊 Results'])

if 'Predict' in page:
    choice = st.selectbox('Model', list(MODELS))
    file = st.file_uploader('Upload a brain MRI', type=['jpg', 'jpeg', 'png'])
    if file:
        image = Image.open(file)
        model = load_model(MODELS[choice])
        x = prepare(image)
        cam, probs = gradcam(model, x)
        c = int(probs.argmax())

        left, right = st.columns(2)
        left.metric('Prediction', CLASSES[c].title(), border=True)
        right.metric('Model confidence', f'{probs[c]:.1%}', border=True)

        with st.container(border=True):
            st.write('**Probability of each class**')
            for name, p in zip(CLASSES, probs):
                st.progress(float(p), text=f'{name.title()}: {p:.1%}')

        st.subheader('Explanation')
        a, b, d = st.columns(3)
        a.image(image.convert('RGB').resize((128, 128)), caption='Original MRI', width='stretch')
        b.image(overlay(image, cam), caption='Grad-CAM', width='stretch')
        d.image(overlay(image, occlusion(model, x, c)), caption='Occlusion', width='stretch')
        st.info('Red and yellow areas influenced the model most. They do not prove the tumor location.')
    else:
        st.info('Upload an MRI image to begin.')

elif 'Hospitals' in page:
    tabs = st.tabs(['IID', 'Non-IID'])
    for tab, name in zip(tabs, ['iid', 'noniid']):
        with tab:
            data = json.loads((ROOT / 'results' / f'{name}.json').read_text())
            table = pd.DataFrame(data['clients'], index=['Hospital 1', 'Hospital 2', 'Hospital 3'])
            for col, (hospital, row) in zip(st.columns(3), table.iterrows()):
                col.metric(hospital, f'{row.sum():,} images', border=True)
            st.subheader('Images per class')
            st.dataframe(table, width='stretch')
            st.bar_chart(table, stack=False)
            st.subheader('Accuracy after each round')
            history = pd.DataFrame(data['history'], index=range(1, 6))
            st.line_chart(history['accuracy'])

else:
    results = pd.read_csv(ROOT / 'results' / 'results.csv', index_col=0)
    for col, (name, row) in zip(st.columns(3), results.iterrows()):
        col.metric(name, f"{row['accuracy']:.2%}", f"F1 {row['f1']:.4f}",
                   delta_color='off', delta_arrow='off', border=True)
    st.subheader('All metrics')
    st.dataframe(results, width='stretch')
    st.subheader('Comparison')
    st.bar_chart(results[['accuracy', 'f1']], stack=False)