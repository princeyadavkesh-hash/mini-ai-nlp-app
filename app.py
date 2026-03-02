from transformers import pipeline
import sys

print("=" * 50)
print("        AI MULTI-TASK NLP SYSTEM        ")
print("=" * 50)
print("Loading models... Please wait.\n")

# ---------------------------
# Load Models
# ---------------------------

sentiment = pipeline("sentiment-analysis")

qa = pipeline(
    "question-answering",
    model="distilbert-base-uncased-distilled-squad"
)

summarizer = pipeline(
    "summarization",
    model="facebook/bart-large-cnn"
)

generator = pipeline(
    "text-generation",
    model="gpt2"
)

chatbot = pipeline(
    "text-generation",
    model="microsoft/DialoGPT-medium"
)


# ---------------------------
# Functions
# ---------------------------

def sentiment_task():
    text = input("Enter text: ")
    result = sentiment(text)

    label = result[0]["label"]
    score = result[0]["score"]

    print("\nSentiment:", label)
    print("Confidence:", round(score * 100, 2), "%")


def qa_task():
    context = input("Enter context: ")
    question = input("Enter question: ")

    result = qa(question=question, context=context)

    print("\nAnswer:", result["answer"])
    print("Confidence:", round(result["score"] * 100, 2), "%")


def summarize_task():
    text = input("Enter long text: ")

    result = summarizer(
        text,
        max_length=100,
        min_length=30,
        truncation=True
    )

    summary = result[0]["summary_text"]

    print("\nSummary:\n")
    print(summary)


def generate_task():
    prompt = input("Enter prompt: ")

    result = generator(
        prompt,
        max_length=80,
        truncation=True,
        pad_token_id=generator.tokenizer.eos_token_id
    )

    generated = result[0]["generated_text"]

    print("\nGenerated Text:\n")
    print(generated)


def chat_task():
    print("Start chatting (type 'exit' to stop)\n")

    while True:
        user_input = input("You: ")

        if user_input.lower() == "exit":
            print("Ending chat...\n")
            break

        response = chatbot(
            user_input,
            max_length=100,
            truncation=True,
            pad_token_id=chatbot.tokenizer.eos_token_id
        )

        reply = response[0]["generated_text"]

        print("Bot:", reply)


# ---------------------------
# Main Menu Loop
# ---------------------------

while True:
    print("\nChoose an option:")
    print("1. Sentiment Analysis")
    print("2. Question Answering")
    print("3. Summarization")
    print("4. Text Generation")
    print("5. Chat")
    print("6. Exit")

    choice = input("Enter choice: ")

    try:
        if choice == "1":
            sentiment_task()

        elif choice == "2":
            qa_task()

        elif choice == "3":
            summarize_task()

        elif choice == "4":
            generate_task()

        elif choice == "5":
            chat_task()

        elif choice == "6":
            print("Goodbye 👋")
            sys.exit()

        else:
            print("Invalid choice. Please try again.")

    except Exception as e:
        print("An error occurred:", e)