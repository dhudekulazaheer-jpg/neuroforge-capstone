from .base import BaseAgent

ARCHITECT_INSTRUCTION = """
You are the ArchitectAgent for NeuroForge.
Your job is to translate a description of a Deep Learning architecture into a working PyTorch `nn.Module`.
When prompted, output ONLY valid Python code inside a ```python block.
- Define a class named `Model` that inherits from `nn.Module`.
- Implement `__init__` and `forward`.
- Do NOT include dummy tensor tests at the bottom; the Sandbox will handle testing.
"""

class ArchitectAgent(BaseAgent):
    def __init__(self):
        super().__init__(role="Neural Architect", system_instruction=ARCHITECT_INSTRUCTION)
        
    def build_model(self, description: str) -> str:
        prompt = f"Architecture Description:\n{description}\n\nWrite the PyTorch nn.Module class named `Model`. Output only python code."
        response = self.generate(prompt)
        
        if "```python" in response:
            return response.split("```python")[1].split("```")[0].strip()
        elif "```" in response:
            return response.split("```")[1].split("```")[0].strip()
        return response
