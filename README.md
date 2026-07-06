# 🧠 NeuroForge: Autonomous Deep Learning Swarm

**Submission for the Kaggle 5-Day AI Agents Capstone Project**
**Track:** Freestyle / Advanced Agentic Workflows

NeuroForge is a highly advanced multi-agent system that autonomously translates theoretical Deep Learning architecture descriptions into working PyTorch code, debugs its own tensor mathematics, and streams live training metrics to a professional UI.

## 🚀 The Core Innovation: Autonomous Tensor Debugging
The hardest part of implementing Deep Learning architectures (like CNNs) is calculating the flattened tensor dimensions between convolutional and linear layers. 
NeuroForge features an autonomous **Mechanic Agent (Debugger)** that intercepts PyTorch `RuntimeError` traces, dynamically recalculates the matrix dimensions based on dummy tensor forward passes, and rewrites the source code until the network compiles flawlessly.

## 🏗️ Architecture

1. **Architect Agent (Designer)**: Translates natural language descriptions (e.g., "3-layer CNN with ReLU") into a raw PyTorch `nn.Module` definition.
2. **Debugger Agent (Mechanic)**: Analyzes Python stack traces from failed forward passes to fix tensor shape mismatches (e.g., adjusting `in_features`).
3. **Trainer Agent (Coach)**: Autonomously writes synthetic training loops and hooks into the UI to stream real-time loss metrics.
4. **Sandbox MCP**: A secure local subprocess executor that safely tests the PyTorch code and captures stdout/stderr for the agents.

## ⚙️ How to Run

1. Clone this repository.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Set your Gemini API Key in a `.env` file:
   ```env
   GEMINI_API_KEY=your_api_key_here
   ```
4. Launch the Enterprise Command Center:
   ```bash
   streamlit run app.py
   ```

## 🎥 Demo
*(Insert YouTube or Loom link here showing the swarm fixing a tensor mismatch in real-time)*

## 🛠️ Tech Stack
- **AI Framework**: `google.genai` (Gemini 2.5 Flash)
- **Deep Learning**: `PyTorch`
- **Frontend**: `Streamlit` (with custom enterprise CSS)
- **Execution**: Custom Python Subprocess Sandbox (MCP Pattern)
