
import tiktoken

encoding = tiktoken.get_encoding("cl100k_base")

models = [
    ["GPT-6.2", "OpenAI", "Closed", "1.05M", "Reasoning and coding"],
    ["Claude Sonnet 5.5", "Anthropic", "Closed", "1M", "Writing and analysis"],
    ["Llama 4 Scout", "Meta", "Open weights", "10M", "Self hosting"],
    ["Gemini 2.5 Pro", "Google", "Closed", "1M", "Multimodal tasks"]
]

print("MODEL COMPARISON")

for model in models:
    print(model)

texts = {
    "Sentence": "Python is easy to learn.",
    "Paragraph": "Python is used for data analysis and machine learning.",
    "Page": "Python is a programming language. " * 150,
    "JSON": '{"name":"Karthi","skills":["Python","SQL"]}',
    "Tamil": "வணக்கம், நான் பைதான் கற்றுக்கொள்கிறேன்."
}

print("\nTOKEN COUNT")

for name, text in texts.items():
    tokens = len(encoding.encode(text))
    words = len(text.split())
    ratio = round(words / tokens, 2) if tokens else 0

    print(name, "Words:", words,
          "Tokens:", tokens, "Words per token:", ratio)


def estimate_cost(input_tokens, output_tokens, price_in, price_out):
    input_cost = input_tokens * price_in / 1000000
    output_cost = output_tokens * price_out / 1000000
    return input_cost + output_cost


print("\nMONTHLY COST")

monthly_input = 1000 * 1500 * 30
monthly_output = 1000 * 400 * 30

cost = estimate_cost(monthly_input, monthly_output, 2, 10)

print("Input tokens:", monthly_input)
print("Output tokens:", monthly_output)
print("Monthly cost in USD:", round(cost, 2))
print("Sample prices: Input $2 and Output $10 per 1M tokens")


print("\nCONTEXT WINDOW TEST")

for name, text in texts.items():
    count = len(encoding.encode(text))

    if count <= 8000:
        result = "Fits in 8K"
    else:
        result = "Does not fit in 8K"

    if count <= 128000:
        result2 = "Fits in 128K"
    else:
        result2 = "Does not fit in 128K"

    print(name, result, result2)


print("\nMODEL RECOMMENDATION")

print("Public customer support - GPT")
print("1. Understands customer questions")
print("2. Supports different languages")
print("3. Helps with customer queries")
print("4. Supports API integration")
print("5. Useful for customer support automation")

print("\nPrivate on-premise tool - Llama")
print("1. Open model weights")
print("2. Can run on private servers")
print("3. Provides data control")
print("4. Can be customized")
print("5. Useful for private applications")


print("\nOFFICIAL SOURCES")
print("OpenAI: https://developers.openai.com/api/docs/models")
print("Claude: https://platform.claude.com/docs/en/models/overview")
print("Llama: https://github.com/meta-llama/llama-models")
print("Gemini: https://ai.google.dev/gemini-api/docs/models")

print("\nTASK 1 COMPLETED SUCCESSFULLY")
