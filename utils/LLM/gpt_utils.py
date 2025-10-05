import os
import requests
import base64
from io import BytesIO
from PIL import Image
from openai import OpenAI
from dotenv import load_dotenv

# -------------------------------
# Load API key from .env
# -------------------------------
load_dotenv()
HF_TOKEN = os.getenv("HUGGINGFACE_API_KEY")
print(HF_TOKEN)  # make sure your .env has HF_TOKEN=<your_api_key>
if not HF_TOKEN:
    raise ValueError("Set your Hugging Face API key in .env as HF_TOKEN")

# -------------------------------
# API endpoints
# -------------------------------


headers = {
    "Authorization": f"Bearer {HF_TOKEN}",
    "Content-Type": "application/json"
}

client = OpenAI(
    base_url="https://router.huggingface.co/v1",
    api_key=HF_TOKEN
)

# -------------------------------
# Helper: encode local image to base64
# -------------------------------
def encode_image(img, size=(512, 512)):
    img = img.resize(size)
    buffer = BytesIO()
    img.save(buffer, format="JPEG")
    buffer.seek(0)
    return base64.b64encode(buffer.read()).decode("utf-8")


# -------------------------------
# Chat_w_Vision for Qwen
# -------------------------------
class Chat_w_Vision:
    def __init__(self, img) -> None:
        """
        image_path: local path to the image
        """
        self.base64_image = encode_image(img)
        self.messages = []
        self.history = []

    def create_initial_message(self, question: str):
        msg = {
            "role": "user",
            "content": [
                {"type": "text", "text": question},
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{self.base64_image}"}}
            ]
        }
        self.messages.append(msg)

    def create_follow_message(self, question: str):
        msg = {"role": "user", "content": [{"type": "text", "text": question}]}
        self.messages.append(msg)

    def ask_GPT(self, question: str, show_chats=True):
        if not self.messages:
            self.create_initial_message(question)
        else:
            self.create_follow_message(question)

        payload = {
            "messages": self.messages,
            "model": "Qwen/Qwen3-VL-235B-A22B-Instruct:novita",
            "max_tokens": 100
        }

        completion = client.chat.completions.create(
            model="Qwen/Qwen3-VL-235B-A22B-Instruct:novita",
            messages = self.messages
        )

        # resp = requests.post(QWEN_API_URL, headers=headers, json=payload)
        # try:
        #     response = resp.json()
        # except Exception as e:
        #     print("Error decoding Qwen response:", e)
        #     print("Raw response:", resp.text)
        #     return None

        # if "error" in response:
        #     print("Qwen API error:", response["error"])
        #     return None
        gpt_message = completion.choices[0].message
        self.history.append(gpt_message)
        self.messages.append(gpt_message)

        if show_chats:
            print(f"Agent: {question}")
            print("=============================")
            print(f"LLM: {gpt_message.content}")
            print("=============================")

        return gpt_message.content


# -------------------------------
# Chat for QWEN text-only
# -------------------------------
class Chat:
    def __init__(self):
        self.messages = []
        self.history = []
        

    def add_message(self, message: str):
        self.messages.append({"role": "user", "content": message})

    def ask_GPT(self, question: str, show_chats=True):
        self.add_message(question)

        # payload = {
        #     "inputs": question,
        #     "model": "featherless-ai/LLaMA-2-7B",
        # }

        # resp = requests.post(LLAMA_API_URL, headers=headers, json=payload)
        completion = client.chat.completions.create(
            model="Qwen/Qwen3-235B-A22B-Instruct-2507:nebius",
            messages=self.messages,
        )

        # try:
        #     response = resp.json()
        # except Exception as e:
        #     print("Error decoding LLaMA response:", e)
        #     return None

        # if "error" in response:
        #     print("LLaMA API error:", response["error"])
        #     return None

        gpt_message = completion.choices[0].message
        self.history.append(gpt_message)
        self.messages.append(gpt_message)

        if show_chats:
            print(f"Agent: {question}")
            print("=============================")
            print(f"LLM: {gpt_message.content}")
            print("=============================")

        return gpt_message.content

