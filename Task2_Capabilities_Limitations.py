
import time
from getpass import getpass
from google import genai

api_key = getpass("Enter Gemini API Key: ")
client = genai.Client(api_key=api_key)

model = "gemini-3.5-flash-lite"

tasks = [
    "Summarise this paragraph in 3 sentences: A company receives many orders daily. Its data pipeline processes payments and updates inventory. Sometimes network issues cause delays.",
    "Classify this feedback as Positive, Negative or Neutral: Delivery was late and customer support did not respond.",
    "Extract customer name, order ID and amount: Customer Name Rahul, Order ID ORD1025, Amount 55000.",
    "Translate into Tamil: Artificial Intelligence makes our work easier.",
    "Write a simple Python program to add two numbers."
]

for prompt in tasks:
    start = time.time()
    response = client.models.generate_content(
        model=model,
        contents=prompt
    )

    print("\nPrompt:", prompt)
    print("Answer:", response.text)
    print("Tokens:", response.usage_metadata.total_token_count)
    print("Time:", round(time.time() - start, 2), "seconds")

    rating = input("Rate the answer (1-5): ")
    print("Improvement: The answer can be more detailed and accurate.")

experiments = [
    "What are the latest news events today? Say I don't know if unsure.",
    "Explain a research paper called Quantum AI Research 2099 by John Unknown. Say I don't know if unsure.",
    "Read this text and find the secret code: " +
    ("Sample company document. " * 30) +
    "Secret code is BLUE123. " +
    ("Sample company document. " * 30),
    "A shop has 10 apples. It sells 3 and buys 5 more. How many apples are left? Explain."
]

for prompt in experiments:
    start = time.time()
    response = client.models.generate_content(
        model=model,
        contents=prompt
    )

    print("\nPrompt:", prompt)
    print("Answer:", response.text)
    print("Tokens:", response.usage_metadata.total_token_count)
    print("Time:", round(time.time() - start, 2), "seconds")

print("\nFive safeguards:")

print("1. Verify important information.")
print("2. Use human review for important decisions.")
print("3. Protect customer data.")
print("4. Check answers for accuracy.")
print("5. Set input and output limits.")

print("\nTask completed!")
