import os
from dotenv import load_dotenv
load_dotenv()
from google import genai
from google.genai import types

class BaseAgent:
    def __init__(self, role, system_instruction, model_name="gemini-2.5-flash"):
        self.role = role
        self.system_instruction = system_instruction
        self.model_name = model_name
        
        api_key = os.environ.get("GEMINI_API_KEY")
        if not api_key:
            self.client = None
            self.chat_session = None
        else:
            self.client = genai.Client()
            self.chat_session = self.client.chats.create(
                model=self.model_name,
                config=types.GenerateContentConfig(
                    system_instruction=self.system_instruction,
                    temperature=0.2 # Low temp for coding tasks
                )
            )

    def generate(self, prompt: str) -> str:
        if not self.chat_session:
            return "Error: GEMINI_API_KEY not set in environment."
        try:
            response = self.chat_session.send_message(prompt)
            return response.text
        except Exception as e:
            return f"Error communicating with Gemini API: {str(e)}"
