import os
import kagglehub
from getpass import getpass
from groq import Groq




path = kagglehub.dataset_download("uciml/iris")

print("Iris dataset downloaded successfully!")
print("Dataset Path:", path)




if "1234" not in os.environ:
    os.environ["1234"] = getpass("Enter your Groq API Key:1234 ")

client = Groq(
    api_key=os.environ["1234"]
)




BOT_NAME = "Aira"

PERSONALITY = """
You are Aira, a friendly, intelligent and patient AI assistant.
You explain difficult technical concepts in a simple way.
You are especially good at Python, AI, Machine Learning and datasets.
"""

LANGUAGE = "English"

TONE = "Friendly, simple and encouraging"

PURPOSE = """
Help users learn Python, Artificial Intelligence,
Machine Learning and Data Science.
"""

BEHAVIOR = """
- Explain everything step by step.
- Assume the user is a beginner.
- Give examples whenever useful.
- Give working Python code for programming questions.
- Explain the code clearly.
- Help the user understand the Iris dataset.
- Be accurate and helpful.
"""



DATASET_CONTEXT = f"""
The Iris dataset was downloaded from Kaggle using:

kagglehub.dataset_download("uciml/iris")

Dataset path:
{path}

Dataset name:
Iris Species

The dataset contains Iris flower measurements:

1. SepalLengthCm
2. SepalWidthCm
3. PetalLengthCm
4. PetalWidthCm
5. Species

It is commonly used for supervised Machine Learning
classification problems.
"""




SYSTEM_PROMPT = f"""
Your name is {BOT_NAME}.

PERSONALITY:
{PERSONALITY}

LANGUAGE:
{LANGUAGE}

TONE:
{TONE}

PURPOSE:
{PURPOSE}

BEHAVIOR:
{BEHAVIOR}

DATASET INFORMATION:
{DATASET_CONTEXT}

Always give beginner-friendly explanations.
"""



messages = [
    {
        "role": "system",
        "content": SYSTEM_PROMPT
    }
]




def chat(user_input):

    messages.append({
        "role": "user",
        "content": user_input
    })

    completion = client.chat.completions.create(
        model="openai/gpt-oss-120b",
        messages=messages,
        temperature=1,
        max_completion_tokens=2048,
        top_p=1,
        reasoning_effort="medium",
        stream=True,
        stop=None
    )

    print(f"\n{BOT_NAME}: ", end="")

    assistant_response = ""

    for chunk in completion:

        if chunk.choices[0].delta.content:

            text = chunk.choices[0].delta.content

            print(text, end="", flush=True)

            assistant_response += text

    print()

    messages.append({
        "role": "assistant",
        "content": assistant_response
    })




print("\n" + "=" * 50)
print("          AIRA CUSTOM AI CHATBOT")
print("=" * 50)

print("Dataset: Iris Species")
print("Dataset Path:", path)

print("\nCommands:")
print("exit     - Exit chatbot")
print("clear    - Clear memory")
print("settings - Show settings")

print("\nAira is ready! 🤖")




while True:

    user_input = input("\nYou: ").strip()


    # EXIT
    if user_input.lower() == "exit":

        print(f"\n{BOT_NAME}: Goodbye! 👋")
        break


    # CLEAR MEMORY
    elif user_input.lower() == "clear":

        messages = [
            {
                "role": "system",
                "content": SYSTEM_PROMPT
            }
        ]

        print(f"\n{BOT_NAME}: Memory cleared!")


    # SETTINGS
    elif user_input.lower() == "settings":

        print("\n========== AIRA SETTINGS ==========")
        print("Name     :", BOT_NAME)
        print("Language :", LANGUAGE)
        print("Tone     :", TONE)
        print("Dataset  :", "Iris Species")
        print("Path     :", path)
        print("===================================\n")


    # EMPTY INPUT
    elif user_input == "":

        print("Aira: Please enter something.")


    # NORMAL CHAT
    else:

        try:
            chat(user_input)

        except Exception as e:
            print("\nError:", e)
