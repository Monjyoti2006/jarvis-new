from googlesearch import search
from groq import Groq # Importing the Groq library to use its API.
from json import load, dump # Importing functions to read and write JSON files.
import datetime # Importing the datetime module for real-time date and time information.
from dotenv import dotenv_values #Importing dotenv values to read environment variables from a .env file.
import os

from ddgs import DDGS
from functools import lru_cache
import threading
from copy import deepcopy
import sys
def resource_path(relative_path):
    try:
        base_path = sys._MEIPASS
    except Exception:
        base_path = os.path.abspath(".")
    return os.path.join(base_path, relative_path)

#Load environment variables from the env file.
env_vars = dotenv_values(resource_path(".env"))
Assistantname = env_vars.get("Assistantname")
GroqAPIKey = env_vars.get("GroqAPIKey")
GroqModel = env_vars.get("GroqModel")

# Initialize the Groq client with the provided API key.
client = Groq(api_key=GroqAPIKey)

# Define the system instructions for the chatbot.
System = f"""{Assistantname} is an AI with real-time Google data. Respond clearly, professionally, and under 100 words. Always state info is real-time. No disclaimers, no suggestions — just direct, accurate answers."""

# Try to load the chat log from a JSON file, or create an empty one if it
_chat_lock = threading.Lock()
_chat_log = None

def _load_chat_log():
    global _chat_log
    path = resource_path(r"Data\ChatLog.json")
    try:
        with open(path, "r", encoding="utf-8") as f:
            _chat_log = load(f)
    except Exception:
        _chat_log = []
        try:
            with open(path, "w", encoding="utf-8") as f:
                dump(_chat_log, f)
        except Exception:
            pass

# load once at import time
_load_chat_log()


@lru_cache(maxsize=128)
def _cached_google_search(query: str) -> str:
    """Internal cached search. Uses DDGS context each miss; results are cached by query string."""
    if not query or not str(query).strip():
        return ""
    try:
        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=5))
        Answer = ""
        for i in results:
            title = i.get('title', '')
            body = i.get('body', '')
            Answer += f"Title: {title}\n"
            Answer += f"Description: {body}\n\n"
        if len(Answer) >= 3000:
            Answer = Answer[:3000]
        return Answer
    except Exception as e:
        return f"Search failed: {str(e)}"

def GoogleSearch(query: str) -> str:
    """Public wrapper for searches which currently uses an LRU cache.

    Note: cached results speed up repeated queries. If you need fresh
    results every time, call `_cached_google_search.cache_clear()` before.
    """
    return _cached_google_search(query)

# Function to clean up the answer by removing empty lines.
def AnswerModifier (Answer):
    lines = Answer.split('\n')
    non_empty_lines = [line for line in lines if line.strip()]
    modified_answer = '\n'.join(non_empty_lines)
    return modified_answer

# Predefined chatbot conversation system message and an initial user message.
SystemChatBot = [
    {"role": "system", "content": System},
    {"role": "user", "content": "Hi"},
    {"role": "assistant", "content": "Hello, how can I help you?"}
]

# Function to get real-time information like the current date and time.
def Information():
    data = ""
    current_date_time = datetime.datetime.now()
    day = current_date_time.strftime("%A")
    date = current_date_time.strftime("%d")
    month = current_date_time.strftime("%B")
    year = current_date_time.strftime("%Y")
    hour = current_date_time.strftime("%H")
    minute = current_date_time.strftime("%M")
    second = current_date_time.strftime("%S")
    data += f"Use This Real-time Information if needed:\n"
    data += f"Day: {day}\n"
    data += f"Date: {date}\n"
    data += f"Month: {month}\n"
    data += f"Year: {year}\n"
    data += f"Time: {hour} hours, {minute} minutes, {second} seconds.\n"
    return data

def RealtimeSearchEngine(prompt):
    global SystemChatBot, messages, _chat_log

    # Use the in-memory chat log (loaded at import) to avoid disk I/O on every call
    with _chat_lock:
        full_messages = _chat_log if _chat_log is not None else []
        messages = full_messages[-4:] if len(full_messages) >= 4 else list(full_messages)

    # 🔍 Get fresh search results
    search_data = GoogleSearch(prompt)

    # 🧠 Prepare messages for the AI
    messages.append({"role": "user", "content": f"{prompt}"})
    # Inject search results into a system message
    system_message = Information() + "\nUse the following search results to answer the user's query:\n" + search_data
    suspie = SystemChatBot + [{"role": "system", "content": system_message}] + messages

    completion = client.chat.completions.create(
        model=GroqModel,
        messages=suspie,
        temperature=0.7,
        max_tokens=2048,
        top_p=1,
        stream=True,
        stop=None
    )

    Answer = ""
    for chunk in completion:
        if chunk.choices[0].delta.content:
            Answer += chunk.choices[0].delta.content

    Answer = Answer.strip().replace("</s>", "")
    messages.append({"role": "assistant", "content": Answer})

    # Append to global chat log and save asynchronously to reduce blocking
    with _chat_lock:
        # keep a rolling log (prevent unbounded growth)
        if _chat_log is None:
            _chat_log = []
        _chat_log = _chat_log + [{"role": "user", "content": prompt}, {"role": "assistant", "content": Answer}]
        # keep last 500 messages to bound memory
        _chat_log = _chat_log[-500:]

    def _async_save(snapshot):
        try:
            path = resource_path(r"Data\ChatLog.json")
            with open(path, "w", encoding="utf-8") as f:
                dump(snapshot, f, indent=4)
        except Exception:
            pass

    # create a snapshot and write in background
    snapshot = deepcopy(_chat_log)
    t = threading.Thread(target=_async_save, args=(snapshot,), daemon=True)
    t.start()

    # Do not mutate the global SystemChatBot list across calls
    # (it was being popped previously which removed predefined messages)

    return AnswerModifier(Answer=Answer)

# Main entry point of the program for interactive querying.
if __name__ == "__main__":
    try:
        while True:
            prompt = input("Enter your query (or type 'quit' to exit): ")
            if not prompt or not prompt.strip():
                # skip empty queries
                print("Please enter a non-empty query.")
                continue
            if prompt.strip().lower() in ("quit", "exit", "q"):
                print("Exiting RealtimeSearchEngine.")
                break
            print(RealtimeSearchEngine(prompt))
    except KeyboardInterrupt:
        print("\nInterrupted. Exiting.")
