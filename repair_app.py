import streamlit as st
import openai
import os
import json
from repair_logic import safe_chat

# ---- Page Config ----
st.set_page_config(page_title="RepAIr", page_icon="🔧", layout="wide")

# ---- Header ----
st.title("🛠️ RepAIr")
st.caption("🤖🪛An AI-powered repair and maintenance assistant | 🔍⚙️Type in your product → 🧰✨Get instant solutions.")

# ---- OpenAI Client ----
client = openai.OpenAI()
def ask_ai(prompt, temperature=0.3):
    """Send a prompt to GPT and return the response."""
    response = client.chat.completions.create(
        model=os.environ.get("OPENAI_MODEL", "gpt-5.4-mini"),   # model id arrives via env (separate process, notebook imports not in scope)
        messages=[{"role": "user", "content": prompt}],
        temperature=temperature
    )
    return response.choices[0].message.content

# ---- Main Content to create text box for user to add their question ----
def answer_question(question: str) -> str:
    # Called the safe_chat function from the repair_logic.py file to generate answer to user question
    return safe_chat(question) # used the safe_chat function from the repair_logic.py file

with st.form("question_form"):
    question = st.text_area("Your question", placeholder="Type here...")
    submitted = st.form_submit_button("Ask")

# check to see if user has entered a question
# if question is entered, an indication that the question is being processed appears and then
# the model's response is displayed
if submitted:
    if question.strip():
        with st.spinner("Thinking..."):
            answer = answer_question(question)
        st.subheader("Answer")
        st.write(answer)
# if no question is entered, model requests user to enter a question
    else:
        st.warning("Please enter a question.")
