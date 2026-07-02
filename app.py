import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import os, io, base64, psutil, time
from langchain_experimental.agents import create_pandas_dataframe_agent
from langchain_groq import ChatGroq
from scipy.stats import ks_2samp, entropy
from sklearn.metrics import *

# ==========================================
# 1. SETTINGS
# ==========================================
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

st.set_page_config(page_title="Turbo AI Analyst", layout="wide")

# Sidebar - Real-time Hardware Telemetry
with st.sidebar:
    st.title("🔋 System Stats")
    cpu_usage = psutil.cpu_percent()
    ram_usage = psutil.virtual_memory().percent
    st.metric("CPU Load", f"{cpu_usage}%")
    st.metric("RAM Usage", f"{ram_usage}%")
    st.divider()
    if st.button("🗑️ Clear Workspace"):
        st.session_state.messages = []
        st.rerun()

# ==========================================
# 2. THE MASTER "MATH-READY" PREFIX
# ==========================================
# This prefix tells the AI exactly which Python functions to use for your complex list
prefix = """
You are the Turbo Omni-Engineer. You provide INSTANT results for complex metrics.
MATH RULES:
1. DATA DRIFT: Use 'scipy.stats.ks_2samp' for KS Test. For KL/JS Divergence, use 'scipy.stats.entropy'.
2. PSI: To calculate Population Stability Index, bin the data into 10 groups and compare.
3. ML METRICS: Use 'sklearn.metrics' (accuracy, recall, f1, precision, roc_auc_score, log_loss).
4. REGRESSION: Use 'mean_absolute_error', 'mean_squared_error', 'r2_score'.
5. SYSTEM: Use 'psutil.cpu_percent()' and 'time.time()' for throughput.
6. TARGET: Assume the last column is the target (y). Always drop it from X.

OUTPUT: Exactly one BOLD heading, the calculated value, then the plot. NO filler text.
"""

# ==========================================
# 3. INTERFACE
# ==========================================
st.title("💠 Turbo Omni-Engineer AI")
st.caption("Drift Monitoring | Advanced ML | System Telemetry | GenAI Eval")

uploaded_file = st.file_uploader("Upload Dataset", type=["csv","xlsx","json","parquet"])

if uploaded_file:
    # Universal Loader
    ext = os.path.splitext(uploaded_file.name)[-1].lower()
    df = pd.read_csv(uploaded_file) if ext == ".csv" else pd.read_excel(uploaded_file)
    df.columns = [str(c).strip().lower().replace(" ", "_") for c in df.columns]

    with st.expander("🔍 View Raw Dataset", expanded=True):
        st.dataframe(df, use_container_width=True, height=250)

    # Persistent Chat History
    if "messages" not in st.session_state: st.session_state.messages = []
    for m in st.session_state.messages:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])
            if "fig" in m: st.pyplot(m["fig"])

    # --- THE ENGINE ---
    try:
        # Using 70b-versatile for high-end math logic
        llm = ChatGroq(groq_api_key=GROQ_API_KEY, model_name="llama-3.3-70b-versatile", temperature=0)
        
        agent = create_pandas_dataframe_agent(
            llm, df, verbose=False, # Set verbose to False for speed
            agent_type="tool-calling", 
            allow_dangerous_code=True,
            prefix=prefix
        )

        if query := st.chat_input("Ask for KL Divergence, PSI, Accuracy, or Throughput..."):
            st.session_state.messages.append({"role": "user", "content": query})
            with st.chat_message("user"): st.markdown(query)

            with st.chat_message("assistant"):
                plt.clf(); plt.close('all')
                start_time = time.time()
                
                with st.spinner("🚀 Turbo-Inference Running..."):
                    # We wrap the query to ensure it doesn't over-explain
                    response = agent.invoke(f"Execute math on {len(df)} rows and give final value for: {query}")
                
                latency = time.time() - start_time
                res_text = f"{response['output']}\n\n*Latency: {latency:.2f}s | Throughput: {len(df)/latency:.1f} rows/sec*"
                st.markdown(res_text)
                
                # Capture Plot
                fig = plt.gcf()
                msg_entry = {"role": "assistant", "content": res_text}
                if len(fig.get_axes()) > 0:
                    st.pyplot(fig)
                    msg_entry["fig"] = fig
                st.session_state.messages.append(msg_entry)

    except Exception as e:
        st.error(f"Engine Latency Error: {e}")