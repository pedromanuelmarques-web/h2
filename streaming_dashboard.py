
import streamlit as st
import pandas as pd
import numpy as np
import altair as alt
from collections import deque
from datetime import datetime, timedelta
import time, json, requests

st.set_page_config(page_title='Streaming Anomaly Detection', layout='wide')
st.title('Streaming Anomaly Detection — Synthetic Data')

# --- Controls ---
with st.sidebar:
    st.header('Stream & Detection Settings')
    freq_ms = st.slider('Tick every (ms)', 100, 2000, 500, 50)
    window = st.slider('Rolling window (points)', 24, 720, 120, 12)
    method = st.selectbox('Detector', ['Rolling Z-score', 'EWMA variance', 'CUSUM mean shift', 'Buffered Isolation Forest'])
    z_thr = st.slider('Z-score threshold', 2.0, 5.0, 3.0, 0.1)
    ewma_k = st.slider('EWMA variance multiplier (k)', 1.0, 10.0, 4.0, 0.5)
    cusum_thr = st.slider('CUSUM threshold', 1.0, 15.0, 5.0, 0.5)
    if_contam = st.slider('IF contamination (approx %)', 0.5, 10.0, 2.0, 0.5)

    st.header('Teams Alerts (Adaptive Card)')
    webhook_mode = st.selectbox('Webhook mode', ['Teams Workflow Webhook (recommended)', 'Incoming Webhook (legacy)'])
    WEBHOOK_URL = st.text_input('Webhook URL', type='password')
    send_every_n = st.slider('Min seconds between sends', 10, 600, 60, 10)
    auto_send = st.checkbox('Auto-send on anomaly', value=False)

# --- Session state ---
if 't' not in st.session_state:
    st.session_state.t = 0
if 'df' not in st.session_state:
    st.session_state.df = pd.DataFrame(columns=['timestamp','value'])
if 'anoms' not in st.session_state:
    st.session_state.anoms = pd.DataFrame(columns=['timestamp','value','score','method'])
if 'last_send' not in st.session_state:
    st.session_state.last_send = 0.0

# detectors state
if 'ewma' not in st.session_state:
    class EWMA:
        def __init__(self, alpha=0.2):
            self.alpha = alpha; self.m=None; self.v=None
        def update(self, x):
            if self.m is None: self.m=x; self.v=0.0
            else:
                self.m = self.alpha*x + (1-self.alpha)*self.m
                r = x - self.m
                self.v = self.alpha*(r*r) + (1-self.alpha)*self.v
            return self.m, self.v
    st.session_state.ewma = EWMA(alpha=0.2)
if 'cusum' not in st.session_state:
    class CUSUM:
        def __init__(self, drift=0.0, threshold=5.0): self.pos=0.0; self.neg=0.0; self.drift=drift; self.threshold=threshold
        def update(self, x, mean_ref):
            s_pos = max(0.0, self.pos + x - mean_ref - self.drift)
            s_neg = max(0.0, self.neg - (x - mean_ref) - self.drift)
            self.pos, self.neg = s_pos, s_neg
            flag = (s_pos > self.threshold) or (s_neg > self.threshold)
            return flag, max(s_pos, s_neg)
    st.session_state.cusum = CUSUM(threshold=cusum_thr)
if 'buf_if' not in st.session_state:
    from sklearn.ensemble import IsolationForest
    st.session_state.buf = deque(maxlen=240)
    st.session_state.if_model = IsolationForest(n_estimators=200, contamination=if_contam/100.0, random_state=42)
    st.session_state.if_ready = False

# synthetic generator
start = datetime(2024,1,1)

def synth_point(t_idx):
    level = 50
    trend = 0.002 * t_idx
    daily = 5 * np.sin(2*np.pi*(t_idx % 24)/24)
    var = 0.8
    if 500 <= t_idx < 700 or 1200 <= t_idx < 1350:
        var = 2.5
    noise = np.random.normal(0, var)
    x = level + trend + daily + noise
    if np.random.rand() < 0.01:
        x += np.random.choice([12, -12]) + np.random.normal(0, 2)
    ts = start + timedelta(hours=t_idx)
    return ts, x

# detection helpers
def detect_point(x, df_hist):
    win = df_hist['value'].values[-window:]
    if method == 'Rolling Z-score':
        if len(win) < max(10, int(0.1*window)): return False, 0.0
        mu = np.mean(win); sd = np.std(win)+1e-6; z = (x-mu)/sd
        return abs(z) >= z_thr, z
    elif method == 'EWMA variance':
        m,v = st.session_state.ewma.update(x)
        return v > ewma_k*(st.session_state.ewma.v+1e-6), v
    elif method == 'CUSUM mean shift':
        mean_ref = np.mean(win) if len(win)>0 else x
        flag, s = st.session_state.cusum.update(x, mean_ref)
        return flag, s
    else:
        # Buffered Isolation Forest
        st.session_state.buf.append([x])
        if len(st.session_state.buf) == st.session_state.buf.maxlen:
            X = np.array(st.session_state.buf)
            st.session_state.if_model.set_params(contamination=if_contam/100.0)
            st.session_state.if_model.fit(X)
            st.session_state.if_ready = True
        if st.session_state.if_ready:
            score = -st.session_state.if_model.score_samples(np.array([[x]]))[0]
            scores = -st.session_state.if_model.score_samples(np.array(st.session_state.buf))
            thr = np.percentile(scores, 100 - if_contam)
            return score >= thr, score
        return False, 0.0

# Teams webhook
def build_card(title, event):
    body = [
        {"type": "TextBlock", "size": "Medium", "weight": "Bolder", "text": title},
        {"type": "FactSet", "facts": [
            {"title": "Timestamp", "value": str(event['timestamp'])},
            {"title": "Value", "value": f"{event['value']:.3f}"},
            {"title": "Score", "value": f"{event['score']:.3f}"},
            {"title": "Method", "value": event['method']},
        ]}
    ]
    return {"$schema":"http://adaptivecards.io/schemas/adaptive-card.json","type":"AdaptiveCard","version":"1.5","body":body}

def send_to_teams(url, card, mode):
    payload = {"type":"message","attachments":[{"contentType":"application/vnd.microsoft.card.adaptive","content":card}]}
    try:
        r = requests.post(url, headers={"Content-Type":"application/json"}, data=json.dumps(payload).encode('utf-8'), timeout=10)
        return r.status_code, r.text
    except Exception as e:
        return 0, str(e)

# --- Main loop tick ---
# Append one point per rerun
ts, x = synth_point(st.session_state.t)
st.session_state.t += 1
new = pd.DataFrame([[ts, x]], columns=['timestamp','value'])
st.session_state.df = pd.concat([st.session_state.df, new], ignore_index=True)

flag, score = detect_point(x, st.session_state.df)
if flag:
    event = {'timestamp': ts, 'value': x, 'score': float(score), 'method': method}
    st.session_state.anoms = pd.concat([st.session_state.anoms, pd.DataFrame([event])], ignore_index=True)
    # Auto-send respecting rate limit
    now = time.time()
    if auto_send and WEBHOOK_URL and (now - st.session_state.last_send >= send_every_n):
        status, txt = send_to_teams(WEBHOOK_URL, build_card('Streaming anomaly detected', event), webhook_mode)
        st.session_state.last_send = now
        if 200 <= status < 300:
            st.toast(f"Teams webhook accepted (HTTP {status})", icon='✅')
        else:
            st.toast(f"Webhook failed (HTTP {status})", icon='⚠️')

# --- Dashboard ---
counts = {
    'anomalies_total': len(st.session_state.anoms),
    'last_method': method
}
col1, col2, col3 = st.columns(3)
col1.metric('Anomalies (total)', counts['anomalies_total'])
col2.metric('Detector', counts['last_method'])
col3.metric('Stream length', len(st.session_state.df))

# Chart
df_plot = st.session_state.df.copy()
base = alt.Chart(df_plot).encode(x='timestamp:T')
line = base.mark_line(color='#1f77b4').encode(y='value:Q')
if len(st.session_state.anoms)>0:
    points = alt.Chart(st.session_state.anoms).mark_point(color='orange', size=60, opacity=0.8).encode(x='timestamp:T', y='value:Q', tooltip=['timestamp','value','score','method'])
    chart = (line + points).properties(height=380)
else:
    chart = line.properties(height=380)

st.altair_chart(chart, use_container_width=True)

st.subheader('Recent anomalies')
st.dataframe(st.session_state.anoms.tail(50), use_container_width=True)

# Auto-refresh
st.caption('Page auto-refreshes to simulate streaming.')
st.experimental_rerun()
