#!/usr/bin/env python
# coding: utf-8

# In[1]:


import streamlit as st
import torch
import cv2
import numpy as np
import joblib
import time

from torchvision import transforms
from torchvision.models import alexnet, AlexNet_Weights
import torch.nn as nn


# In[2]:


st.set_page_config(page_title="QR Malware Detector", layout="centered")

st.markdown("""
<style>
body {
    background-color: white;
}
.main {
    background-color: white;
}
.stButton>button {
    width: 100%;
    border-radius: 10px;
    height: 3em;
}
.result-box {
    padding: 10px;          
    border-radius: 20px;    
    margin-top: 20px;
    font-size: 20px;        
    width: 100%;             
}
.success-box {
    background-color:rgba(7, 183, 101, 0.77);
    padding: 10px;          
    border-radius: 20px;    
    margin-top: 20px;
    font-size: 20px;        
    width: 40%;                

}
.error-box {
    background-color:rgb(187, 33, 36);
    padding: 10px;          
    border-radius: 20px;    
    margin-top: 20px;
    font-size: 20px;        
    width: 40%;               
}
.benign-score {
    color: white;
    font-size: 16px;
}
.malicious-score {
    color: white;
    font-size: 16px;
}
</style>
""", unsafe_allow_html=True)


# In[3]:


st.title("🔐 QR CODE MALWARE DETECTION")
st.write("Upload a QR code and click **Submit** to analyze.")


# In[4]:


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

alexnet = alexnet(weights=AlexNet_Weights.DEFAULT)

alexnet.classifier = torch.nn.Sequential(
    *list(alexnet.classifier.children())[:-1]
)

alexnet.eval()
alexnet = alexnet.to(device)


# In[5]:


transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485,0.456,0.406],
        std=[0.229,0.224,0.225]
    )
])


# In[6]:


class GRUModel(nn.Module):

    def __init__(self):
        super(GRUModel,self).__init__()

        self.gru = nn.GRU(
            input_size=200,
            hidden_size=128,
            num_layers=2,
            dropout=0.3,
            batch_first=True
        )

        self.fc = nn.Linear(128,2)

    def forward(self,x):
        out,_ = self.gru(x)
        out = out[:,-1,:]
        return self.fc(out)


# In[7]:


model = GRUModel().to(device)

try:
    model.load_state_dict(torch.load("qr_gru_model.pth", map_location=device))
    model.eval()
except:
    st.error("❌ Model file not found. Please train and save model first.")


# In[ ]:


scaler = joblib.load("scaler.pkl")
pca = joblib.load("pca.pkl")
encoder = joblib.load("encoder.pkl")


# In[ ]:


def predict_qr(img):

    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = transform(img)
    img = img.unsqueeze(0).to(device)

    with torch.no_grad():
        feat = alexnet(img)

    feat = feat.cpu().numpy()

    feat_scaled = scaler.transform(feat)
    feat_pca = pca.transform(feat_scaled)

    seq = np.repeat(feat_pca, 10, axis=0)
    seq = seq.reshape(1,10,200)

    seq = torch.tensor(seq, dtype=torch.float32).to(device)

    with torch.no_grad():
        output = model(seq)
        probs = torch.softmax(output, dim=1).cpu().numpy()[0]

    pred = np.argmax(probs)
    label = encoder.inverse_transform([pred])[0]

    return label, probs


# In[ ]:


if "uploaded" not in st.session_state:
    st.session_state.uploaded = None

if "show_output" not in st.session_state:
    st.session_state.show_output = False

uploaded_file = st.file_uploader("📤 Upload QR Code", type=["png","jpg","jpeg"])

if uploaded_file:
    st.session_state.uploaded = uploaded_file
    st.session_state.show_output = False

col1, col2 = st.columns(2)

submit = col1.button("🚀 Submit")
clear = col2.button("🧹 Clear")

if clear:
    st.session_state.uploaded = None
    st.session_state.show_output = False
    st.rerun()


# In[ ]:


if st.session_state.uploaded is not None:

    file = st.session_state.uploaded

    # 🔥 reset pointer (important)
    file.seek(0)

    file_bytes = np.frombuffer(file.read(), np.uint8)

    # safety check
    if file_bytes.size == 0:
        st.error("File is empty!")
        st.stop()

    img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

    if img is None:
        st.error("Invalid image!")
        st.stop()

    st.image(img, caption="Uploaded QR Code", width=250)

    if submit:
        st.session_state.show_output = True

    if st.session_state.show_output:
        with st.spinner("Analyzing QR Code..."):

            start = time.time()
            label, probs = predict_qr(img)
            end = time.time()
    
        st.markdown("---")

        if label.lower() == "benign":
            st.markdown('<div class="success-box">✅ BENIGN</div>', unsafe_allow_html=True)
            st.markdown(f'<span class="benign-score">Benign: {probs[0]*100:.2f}%</span>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="error-box">⚠️ MALICIOUS</div>', unsafe_allow_html=True)
            st.markdown(f'<span class="malicious-score">Malicious: {probs[1]*100:.2f}%</span>', unsafe_allow_html=True)

        # st.markdown(f'<span class="benign-score">Benign: {probs[0]*100:.2f}%</span>', unsafe_allow_html=True)
        # st.markdown(f'<span class="malicious-score">Malicious: {probs[1]*100:.2f}%</span>', unsafe_allow_html=True)

        st.write(f"⏱ Inference Time: {round((end-start)*1000,2)} ms")

