from .base import BaseAgent

TRAINER_INSTRUCTION = """
You are the TrainerAgent for NeuroForge.
You have a working PyTorch `Model` class.
Your job is to write a script that instantiates the model, creates a synthetic dataset (using `torch.randn` and `torch.randint`), and trains the model for a few epochs.
Critically: During the training loop, you must import `write_training_data` from `src.mcp_server` and call it after every epoch to stream metrics to the UI.
Example:
```python
from src.mcp_server import write_training_data
# ... loop ...
write_training_data(epoch=epoch, loss=loss.item())
```
Output the complete script (including the `Model` class definition at the top) inside a ```python block.
"""

class TrainerAgent(BaseAgent):
    def __init__(self):
        super().__init__(role="Trainer", system_instruction=TRAINER_INSTRUCTION)
        
    def write_training_script(self, model_code: str, input_shape: str, epochs: int = 5) -> str:
        prompt = f"Model Code:\n```python\n{model_code}\n```\n\nInput Tensor Shape: {input_shape}\nWrite a training script to train this model for {epochs} epochs on synthetic data (using torch.randn with the provided shape). Remember to call `write_training_data`."
        response = self.generate(prompt)
        
        if "```python" in response:
            return response.split("```python")[1].split("```")[0].strip()
        elif "```" in response:
            return response.split("```")[1].split("```")[0].strip()
        return response
