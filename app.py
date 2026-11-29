"""Crop Yield Forecaster — Streamlit demo of the proposed hybrid model.

Run from the repository root:
    pip install -r requirements.txt
    streamlit run dashboard/app.py
Files used:
  panel_features_v1.0.csv          (yield history, from notebook 01)
  hybrid_test_predictions.csv      (test-year forecasts of all models + 90% interval, built from notebooks 02b/03)
"""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _find(name, folder):
    for p in (ROOT / folder / name, Path(name)):
        if p.exists():
            return p
    raise FileNotFoundError(name)

st.set_page_config(page_title='Crop Yield Forecaster', page_icon='🌾', layout='wide')

CROP = {'Aman': 'Aman rice', 'Aus': 'Aus rice', 'Boro': 'Boro rice', 'Jute': 'Jute', 'Lentil': 'Lentil',
        'Maize 1': 'Maize (Kharif)', 'Maize 2': 'Maize (Rabi)', 'Onion': 'Onion', 'Potato': 'Potato',
        'Rape & Mustard': 'Rapeseed–mustard', 'Wheat': 'Wheat'}
MODELS = {'Hybrid': 'Hybrid (proposed)', 'CNN-LSTM': 'CNN-LSTM', 'LSTM': 'LSTM', 'XGBoost': 'XGBoost',
          'CatBoost': 'CatBoost', 'RandomForest': 'Random Forest', 'Persistence': 'Same as last year'}


@st.cache_data
def load():
    hist = pd.read_csv(_find('panel_features_v1.0.csv', 'data'))
    hist = hist[(hist.Area_acres > 0) & (hist.Production_mt > 0) & hist.qc_flag.isna()].copy()
    hist['yield_tha'] = hist.Production_mt / (hist.Area_acres / 2.47105)
    pred = pd.read_csv(_find('hybrid_test_predictions.csv', 'results'))
    for c in list(MODELS) + ['y', 'lo', 'hi']:
        pred[c + '_tha'] = np.exp(pred[c])
    return hist, pred


hist, pred = load()
st.title('🌾 Crop Yield Forecaster — Bangladesh')
st.caption('Proposed hybrid model (gradient-boosting ensemble + LSTM/GRU/CNN-LSTM). '
           'Each forecast uses only data from years before the forecast year.')

c1, c2, c3 = st.columns([1.3, 1, 1])
district = c1.selectbox('District', sorted(hist.District.unique()), index=sorted(hist.District.unique()).index('Sunamganj'))
crop_label = c2.selectbox('Crop', list(CROP.values()), index=2)
crop = {v: k for k, v in CROP.items()}[crop_label]
year = c3.radio('Test year', ['2021-22', '2022-23', '2023-24', '2024-25'], index=1, horizontal=True)

h = hist[(hist.District == district) & (hist.Crop == crop)].sort_values('FY')
p = pred[(pred.District == district) & (pred.Crop == crop)].sort_values('FY')
row = p[p.FY == year]

if row.empty:
    st.warning('No forecast for this district, crop and year (the crop is not grown or not reported).')
else:
    r = row.iloc[0]
    inside = r.lo_tha <= r.y_tha <= r.hi_tha
    k1, k2, k3, k4 = st.columns(4)
    k1.metric('Hybrid forecast (t/ha)', f'{r.Hybrid_tha:.2f}', help='90% range shown below')
    k1.caption(f'90% range: {r.lo_tha:.2f} – {r.hi_tha:.2f} t/ha')
    k2.metric('Actual yield, BBS (t/ha)', f'{r.y_tha:.2f}')
    k2.caption('✅ Inside the 90% range' if inside else '⚠️ Outside the 90% range')
    k3.metric('Forecast error', f'{(r.Hybrid_tha - r.y_tha) / r.y_tha * 100:+.1f}%')
    k4.metric('Same as last year (t/ha)', f'{r.Persistence_tha:.2f}',
              f'{(r.Persistence_tha - r.y_tha) / r.y_tha * 100:+.1f}% error', delta_color='off')

fig = go.Figure()
fig.add_trace(go.Scatter(x=h.FY, y=h.yield_tha, mode='lines+markers', name='Reported yield (BBS)', line=dict(color='#1d2a22')))
fig.add_trace(go.Scatter(x=p.FY, y=p.Hybrid_tha, mode='markers', name='Hybrid forecast', marker=dict(size=11, color='#2f7a45'),
                         error_y=dict(type='data', symmetric=False, array=p.hi_tha - p.Hybrid_tha,
                                      arrayminus=p.Hybrid_tha - p.lo_tha, color='#2f7a45', thickness=1.5, width=6)))
fig.add_trace(go.Scatter(x=p.FY, y=p.Persistence_tha, mode='markers', name='Same as last year',
                         marker=dict(symbol='line-ew-open', size=16, color='#b7791f', line=dict(width=3))))
fig.add_vrect(x0='2021-22', x1='2024-25', fillcolor='#dcefe0', opacity=0.45, line_width=0, annotation_text='Test years')
fig.update_layout(height=420, yaxis_title='Yield (t/ha)', xaxis_title='Fiscal year', legend=dict(orientation='h', y=1.12),
                  margin=dict(l=10, r=10, t=40, b=10), title=f'{crop_label} in {district}')
st.plotly_chart(fig, use_container_width=True)

left, right = st.columns(2)
with left:
    st.subheader('All models for this selection')
    if not row.empty:
        r = row.iloc[0]
        err = pd.DataFrame({'Model': list(MODELS.values()),
                            'Forecast (t/ha)': [r[m + '_tha'] for m in MODELS],
                            'Error (% of actual)': [abs(r[m + '_tha'] - r.y_tha) / r.y_tha * 100 for m in MODELS]})
        st.dataframe(err.style.format({'Forecast (t/ha)': '{:.2f}', 'Error (% of actual)': '{:.1f}'}), hide_index=True,
                     use_container_width=True)
with right:
    st.subheader('Accuracy by crop (all districts, 4 test years)')
    s = pred.groupby('Crop').apply(lambda g: pd.Series({
        'RMSE hybrid': np.sqrt(((g.y - g.Hybrid) ** 2).mean()),
        'RMSE last-year': np.sqrt(((g.y - g.Persistence) ** 2).mean()),
        'Interval coverage': ((g.y >= g.lo) & (g.y <= g.hi)).mean() * 100}))
    s.index = s.index.map(CROP)
    st.dataframe(s.style.format({'RMSE hybrid': '{:.3f}', 'RMSE last-year': '{:.3f}', 'Interval coverage': '{:.0f}%'}),
                 use_container_width=True)

st.caption('Data: BBS Yearbook of Agricultural Statistics (12 editions), NASA POWER. '
           'FYDP, Daffodil International University — Md Rosafi AL Ashari and Md Shamiul Alim.')
