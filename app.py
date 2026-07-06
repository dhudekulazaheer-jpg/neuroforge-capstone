import streamlit as st
import pandas as pd
import json
import os
import time
from src.agents import ArchitectAgent, DebuggerAgent, TrainerAgent
from src.mcp_server import execute_pytorch_code

# --- UI Setup ---
st.set_page_config(page_title="NeuroForge | DL Swarm", layout="wide")

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=Fira+Code:wght@400;500&display=swap');
    
    .stApp {
        background-color: #0d1117;
        color: #c9d1d9;
        font-family: 'Inter', sans-serif;
    }
    
    .panel {
        background-color: #161b22;
        border: 1px solid #30363d;
        border-radius: 6px;
        padding: 1.5rem;
        margin-bottom: 1rem;
    }
    
    .console {
        font-family: 'Fira Code', monospace;
        font-size: 0.85rem;
        background-color: #010409;
        color: #e6edf3;
        padding: 1rem;
        border-radius: 6px;
        border: 1px solid #30363d;
        white-space: pre-wrap;
        max-height: 400px;
        overflow-y: auto;
    }
    
    .error-text { color: #f85149; }
    .success-text { color: #3fb950; }
    
    h1, h2, h3 { color: #c9d1d9; font-weight: 600; }
</style>
""", unsafe_allow_html=True)

st.title("🧠 NeuroForge: Autonomous Research Swarm")
st.markdown("Translating Deep Learning architectures to working PyTorch code autonomously.")

# --- State ---
if 'agents_init' not in st.session_state:
    try:
        st.session_state.architect = ArchitectAgent()
        st.session_state.debugger = DebuggerAgent()
        st.session_state.trainer = TrainerAgent()
        st.session_state.agents_init = True
    except Exception as e:
        st.error(f"Initialization Error: {e}")
        st.session_state.agents_init = False

if 'current_code' not in st.session_state:
    st.session_state.current_code = ""
if 'logs' not in st.session_state:
    st.session_state.logs = []

def log(msg, type="info"):
    st.session_state.logs.append({"msg": msg, "type": type})

# --- Layout ---
col_control, col_viz = st.columns([1, 2])

with col_control:
    st.markdown("<div class='panel'>", unsafe_allow_html=True)
    st.subheader("Architecture Definition")
    arch_desc = st.text_area("Describe Model", "A 3-layer Convolutional Neural Network (Conv2d, ReLU, MaxPool2d) flattening into a Linear classifier for 10 classes. Input images are 3x32x32.", height=150)
    tensor_shape_input = st.text_input("Input Tensor Shape (comma separated)", "2, 3, 32, 32", help="For audio, try '2, 1, 16000'. For images, '2, 3, 32, 32'")
    
    if st.button("Generate & Train Architecture", type="primary") and st.session_state.agents_init:
        # 1. Architecture Gen
        log("Architect is building initial PyTorch Module...")
        st.session_state.current_code = st.session_state.architect.build_model(arch_desc)
        log("Initial model drafted.", "success")
        
        # 2. Debugging Loop
        max_retries = 3
        for attempt in range(max_retries):
            log(f"Debugger testing forward pass (Attempt {attempt+1})...")
            
            # We inject a small test block at the bottom to verify the forward pass
            shape_tuple_str = f"({tensor_shape_input})"
            test_code = st.session_state.current_code + f"\n\nimport torch\nmodel = Model()\nx = torch.randn{shape_tuple_str}\nout = model(x)\nprint('Forward pass successful. Output shape:', out.shape)\n"
            
            result = execute_pytorch_code(test_code)
            
            if result['status'] == 'success':
                log("Forward pass verified. Tensor shapes align.", "success")
                break
            else:
                log(f"Tensor Mismatch Error:\n{result['stderr']}", "error")
                log("Debugger is recalculating shapes and rewriting code...")
                st.session_state.current_code = st.session_state.debugger.debug_model(
                    st.session_state.current_code, 
                    result['stderr'], 
                    shape_tuple_str
                )
        
        # 3. Training Loop Gen
        log("Trainer is writing synthetic training loop...")
        if os.path.exists("training_metrics.jsonl"):
            os.remove("training_metrics.jsonl")
            
        train_script = st.session_state.trainer.write_training_script(st.session_state.current_code, shape_tuple_str)
        
        # We start training asynchronously so UI can update
        log("Starting local training...")
        with open("train_job.py", "w") as f:
            f.write(train_script)
            
        import subprocess
        # Run training in background so we don't block Streamlit
        subprocess.Popen(['python', 'train_job.py'])
        
    st.markdown("</div>", unsafe_allow_html=True)
    
    st.markdown("<div class='panel'>", unsafe_allow_html=True)
    st.subheader("Agent Telemetry")
    console_html = ""
    for l in reversed(st.session_state.logs):
        color_class = ""
        if l['type'] == 'error': color_class = "error-text"
        elif l['type'] == 'success': color_class = "success-text"
        console_html += f"<div class='{color_class}'>{l['msg']}</div>\n"
        
    st.markdown(f"<div class='console'>{console_html}</div>", unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)

with col_viz:
    st.markdown("<div class='panel'>", unsafe_allow_html=True)
    st.subheader("Live Loss Metrics")
    
    chart_placeholder = st.empty()
    
    # Auto-refresh loop for chart
    if os.path.exists("training_metrics.jsonl"):
        try:
            df = pd.read_json("training_metrics.jsonl", lines=True)
            if not df.empty:
                chart_placeholder.line_chart(df.set_index('epoch')['loss'])
            else:
                chart_placeholder.info("Waiting for epoch 1 to complete...")
        except:
            pass
    else:
        chart_placeholder.info("Training has not started yet.")
        
    # Auto-refresh button (since Streamlit blocks on while loops easily)
    st.button("Refresh Metrics")
    
    st.markdown("</div>", unsafe_allow_html=True)
    
    st.markdown("<div class='panel'>", unsafe_allow_html=True)
    st.subheader("Generated PyTorch Architecture")
    if st.session_state.current_code:
        st.code(st.session_state.current_code, language="python")
    else:
        st.info("No code generated yet.")
    st.markdown("</div>", unsafe_allow_html=True)
