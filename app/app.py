import sys
import numpy as np
import pandas as pd
import streamlit as st
import torch
sys.path.insert(0, "src")
from load_data import load_raw, CHANNELS
from prepare import prepare
from model import build_model


@st.cache_resource
def load():
    _, mean, std, names = prepare()
    model = build_model()
    model.load_state_dict(torch.load("results/model.pt", map_location="cpu"))
    return model.eval(), mean, std, names, load_raw()["test"]


model, mean, std, names, test = load()
st.title("Human activity recognition from phone motion")
t = np.arange(128) / 50

if st.radio("Input", ["Test window", "Upload CSV"], horizontal=True) == "Test window":
    i = st.number_input("Test window index", 0, len(test["X"]) - 1, 0)
    x = test["X"][i]
    st.caption(f"True activity: {names[test['y'][i] - 1]}")
else:
    f = st.file_uploader("CSV with 128 rows x 9 columns, no header, channels in the order body_acc, body_gyro, total_acc")
    if f is None:
        st.stop()
    x = pd.read_csv(f, header=None).values.astype(np.float32)
    if x.shape != (128, 9):
        st.error(f"Expected shape (128, 9), got {x.shape}")
        st.stop()

with torch.no_grad():
    logits, alpha = model(torch.tensor((x - mean) / std, dtype=torch.float32)[None])
probs, alpha = torch.softmax(logits, 1)[0].numpy(), alpha[0].numpy()

st.subheader(f"Predicted: {names[probs.argmax()]} ({probs.max():.1%})")
st.write("Signals")
st.line_chart(pd.DataFrame(x, columns=CHANNELS, index=t))
st.write("Class probabilities")
st.bar_chart(pd.Series(probs, index=names))
st.write("Attention weights over time (s)")
st.line_chart(pd.Series(alpha, index=t))