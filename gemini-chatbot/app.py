import google.generativeai as genai
import gradio as gr

# Configure API
genai.configure(api_key="AIzaSyBWxJOO36OfBjR76stJFc_Sp9B-ep8D1X0")

# Use free-tier model
model = genai.GenerativeModel("models/gemini-flash-latest")

def chat_fn(message, history):
    response = model.generate_content(message)
    return response.text

demo = gr.ChatInterface(
    fn=chat_fn,
    title="🤖 Gemini Chatbot",
    description="Gemini chatbot using Google AI Studio (Free Tier)"
)

demo.launch()
