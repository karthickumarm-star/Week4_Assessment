
import json
import re
import time
from pathlib import Path
from getpass import getpass

from google import genai
from google.genai import types
from pydantic import BaseModel

# Gemini API connection
api_key = getpass("Enter Gemini API Key: ")
client = genai.Client(api_key=api_key)

OUTPUT = Path("Task4_Results")
OUTPUT.mkdir(exist_ok=True)

results = {}
stop_api = False
MODEL = "gemini-3.5-flash-lite"


# Find an available Gemini model
try:
    available = list(client.models.list())
    names = [
        m.name.replace("models/", "")
        for m in available
        if "generateContent" in (m.supported_actions or [])
    ]

    if MODEL not in names:
        flash_models = [n for n in names if "flash" in n.lower()]
        if flash_models:
            MODEL = flash_models[0]

    print("Using model:", MODEL)

except Exception:
    print("Using default model:", MODEL)


# Pydantic models
class Ticket(BaseModel):
    ticket_id: str
    category: str
    priority: str


class TicketBatch(BaseModel):
    items: list[Ticket]


class Resume(BaseModel):
    name: str
    skills: list[str]
    years_experience: float


class ResumeBatch(BaseModel):
    items: list[Resume]


# Common Gemini API function
def ask_ai(prompt, temperature=0, top_p=0.95, schema=None):

    global stop_api

    if stop_api:
        return None

    try:
        config = types.GenerateContentConfig(
            temperature=temperature,
            top_p=top_p
        )

        if schema:
            config.response_mime_type = "application/json"
            config.response_schema = schema

        response = client.models.generate_content(
            model=MODEL,
            contents=prompt,
            config=config
        )

        time.sleep(1.2)
        return response.text

    except Exception as e:
        error = str(e)
        print("\nAPI Error:", error[:500])

        if "429" in error or "RESOURCE_EXHAUSTED" in error:
            stop_api = True
            print("API quota exceeded. Remaining API tests stopped.")

        return None


def get_json(text):
    if not text:
        return None

    try:
        return json.loads(text)
    except Exception:
        pass

    match = re.search(r"\{.*\}|\[.*\]", text, re.S)

    if match:
        try:
            return json.loads(match.group())

        except Exception:
            pass

    return None


# 15 support tickets with expected answers
tickets = [
    {"ticket_id": "T01", "text": "I was charged twice for my order.", "category": "Billing", "priority": "High"},
    {"ticket_id": "T02", "text": "My refund has not arrived.", "category": "Billing", "priority": "Medium"},
    {"ticket_id": "T03", "text": "My invoice amount is incorrect.", "category": "Billing", "priority": "Medium"},
    {"ticket_id": "T04", "text": "I cannot access my payment receipt.", "category": "Billing", "priority": "Low"},
    {"ticket_id": "T05", "text": "My card payment failed but money was deducted.", "category": "Billing", "priority": "High"},
    {"ticket_id": "T06", "text": "The application crashes every time I open it.", "category": "Technical", "priority": "High"},
    {"ticket_id": "T07", "text": "The website is loading very slowly.", "category": "Technical", "priority": "Medium"},
    {"ticket_id": "T08", "text": "I found an error while uploading a file.", "category": "Technical", "priority": "Medium"},
    {"ticket_id": "T09", "text": "The search button is not working.", "category": "Technical", "priority": "Low"},
    {"ticket_id": "T10", "text": "The service is completely unavailable.", "category": "Technical", "priority": "High"},
    {"ticket_id": "T11", "text": "I forgot my account password.", "category": "Account", "priority": "Medium"},
    {"ticket_id": "T12", "text": "Please update my registered email address.", "category": "Account", "priority": "Low"},
    {"ticket_id": "T13", "text": "My account has been locked.", "category": "Account", "priority": "High"},
    {"ticket_id": "T14", "text": "I want to change my profile details.", "category": "Account", "priority": "Low"},
    {"ticket_id": "T15", "text": "Someone accessed my account without permission.", "category": "Account", "priority": "High"}
]

ticket_data = [
    {"ticket_id": t["ticket_id"], "text": t["text"]}
    for t in tickets
]

gold = {t["ticket_id"]: t for t in tickets}


# Three prompt versions
prompts = {
    "V1": """
Classify all the support tickets into Billing,
Technical or Account and assign High, Medium
or Low priority.

Return JSON with ticket_id, category and priority.
""" + json.dumps(ticket_data),

    "V2": """
Role: You are an experienced customer support analyst.

Task: Classify all 15 customer support tickets.

Categories:
Billing, Technical, Account.

Priority:
High, Medium, Low.

Constraints:
Use only the given categories.
Do not skip any ticket.
Use the ticket ID correctly.
Return one result per ticket.

Output format:
JSON containing an items list.
Each item must have ticket_id, category and priority.

Tickets:
""" + json.dumps(ticket_data),

    "V3": """
You are a professional customer support classifier.

Classify all tickets using these examples:

Example 1:
Payment deducted twice = Billing, High.

Example 2:
Website loading slowly = Technical, Medium.

Example 3:
Forgot account password = Account, Medium.

Now classify all the given tickets.

Use only Billing, Technical and Account.
Priority must be High, Medium or Low.

Return JSON with an items list containing
ticket_id, category and priority.

Tickets:
""" + json.dumps(ticket_data)
}


# Task 4: Prompt accuracy comparison
print("\nStarting ticket classification...")

ticket_scores = {}

for version, prompt in prompts.items():

    print("\nRunning", version)

    Path(OUTPUT / f"{version}_prompt.txt").write_text(
        prompt, encoding="utf-8"
    )

    answer = ask_ai(prompt, schema=TicketBatch)

    if answer:
        try:
            data = TicketBatch.model_validate_json(answer)

            predictions = {
                item.ticket_id: item
                for item in data.items
            }

            correct = 0
            category_correct = 0
            priority_correct = 0

            for ticket_id, expected in gold.items():

                actual = predictions.get(ticket_id)

                if actual:
                    if actual.category.lower() == expected["category"].lower():
                        category_correct += 1

                    if actual.priority.lower() == expected["priority"].lower():
                        priority_correct += 1

                    if (
                        actual.category.lower() == expected["category"].lower()
                        and actual.priority.lower() == expected["priority"].lower()
                    ):
                        correct += 1

            ticket_scores[version] = {
                "correct": correct,
                "category_correct": category_correct,
                "priority_correct": priority_correct,
                "accuracy": round(correct / 15 * 100, 2)
            }

            print("Correct:", correct, "/ 15")
            print("Accuracy:", ticket_scores[version]["accuracy"], "%")

        except Exception as e:
            print("Validation error:", e)

    if stop_api:
        break

results["ticket_accuracy"] = ticket_scores


# Five resume paragraphs
resumes = [
    "Rahul is a Python developer with SQL and AWS skills. He has 3 years of experience.",
    "Priya works with Java, Python and machine learning. She has 5 years of experience.",
    "Arun is a data analyst skilled in Excel, SQL and Power BI. He has 2 years of experience.",
    "Divya is a software engineer with Python, Django and AWS skills. She has 4 years of experience.",
    "Kumar works as a data engineer using PySpark, SQL and Snowflake. He has 6 years of experience."
]


# Task 4: JSON extraction without and with JSON mode
print("\nStarting resume extraction...")

resume_prompt = """
Extract the following details from all five resumes:
name, skills and years_experience.

Return a JSON object with an items list.
Each item must contain:
name (string),
skills (list of strings),
years_experience (number).

Resumes:
""" + json.dumps(resumes)

resume_without_json = ask_ai(
    resume_prompt + "\nReturn only JSON.",
    temperature=0
)

resume_with_json = ask_ai(
    resume_prompt,
    temperature=0,
    schema=ResumeBatch
)


def validate_resumes(answer):

    data = get_json(answer)

    if not data:
        return 5, []

    if isinstance(data, dict):
        data = data.get("items", [])

    invalid = 0
    valid_items = []

    if not isinstance(data, list):
        return 5, []

    for item in data:

        try:
            valid = Resume.model_validate(item)
            valid_items.append(valid.model_dump())

        except Exception:
            invalid += 1

    invalid += max(0, 5 - len(data))

    return invalid, valid_items


if resume_without_json:
    invalid1, extracted1 = validate_resumes(resume_without_json)
else:
    invalid1, extracted1 = 5, []

if resume_with_json:
    try:
        parsed = ResumeBatch.model_validate_json(resume_with_json)
        extracted2 = [r.model_dump() for r in parsed.items]
        invalid2 = max(0, 5 - len(extracted2))
    except Exception:
        invalid2, extracted2 = validate_resumes(resume_with_json)
else:
    invalid2, extracted2 = 5, []

print("Without JSON mode invalid:", invalid1, "/ 5")
print("With JSON mode invalid:", invalid2, "/ 5")

results["resume_extraction"] = {
    "without_json_mode": {
        "invalid": invalid1,
        "data": extracted1
    },
    "with_json_mode": {
        "invalid": invalid2,
        "data": extracted2
    }
}


# Task 4: Five arithmetic problems
problems = [
    ("A notebook costs 45 rupees. Three notebooks and one pen costing 20 rupees are purchased. Find the total.", "155"),
    ("A car travels at 60 km per hour for 2.5 hours. Find the distance.", "150"),
    ("24 cookies are shared equally among 6 children. How many does each child get?", "4"),
    ("A shop has 12 apples. It sells 5 apples and buys 4 more. How many apples are there?", "11"),
    ("A bus leaves at 9:15 AM and arrives at 11:05 AM. Find the journey duration in minutes.", "110")
]

print("\nTesting reasoning prompts...")

reasoning_results = {}

for mode in ["Normal", "Step by step"]:

    correct = 0
    answers = []

    for question, expected in problems:

        if mode == "Normal":
            prompt = (
                "Solve this word problem. Give the final answer clearly. "
                "Show only a short calculation.\n" + question
            )
        else:
            prompt = (
                "Think step by step. Show a short calculation and give "
                "the final answer clearly.\n" + question
            )

        answer = ask_ai(prompt)

        if answer:
            numbers = re.findall(r"\d+", answer)

            # Compare the final numeric answer
            is_correct = bool(numbers and numbers[-1] == expected)

            if is_correct:
                correct += 1

            answers.append({
                "question": question,
                "answer": answer,
                "expected": expected,
                "correct": is_correct
            })

        else:
            answers.append({
                "question": question,
                "answer": "API unavailable",
                "expected": expected,
                "correct": False
            })

        if stop_api:
            break

    reasoning_results[mode] = {
        "correct": correct,
        "total": 5,
        "answers": answers
    }

    print(mode, ":", correct, "/ 5")

    if stop_api:
        break

results["reasoning_test"] = reasoning_results


# Task 4: Temperature and Top-P experiment
creative_prompt = """
Write a creative and interesting short story
about a young person learning Artificial Intelligence.
Keep it under 100 words.
Make the story different each time.
"""

print("\nStarting temperature and Top-P test...")

creative_results = {}

for temperature in [0, 0.7, 1.2]:

    for top_p in [0.3, 0.95]:

        key = f"Temperature_{temperature}_TopP_{top_p}"
        outputs = []

        print("\nTesting:", key)

        for run in range(5):

            answer = ask_ai(
                creative_prompt,
                temperature=temperature,
                top_p=top_p
            )

            if answer:
                outputs.append(answer)
                print("Run", run + 1, "completed")

            if stop_api:
                break

        creative_results[key] = {
            "runs": outputs,
            "unique_outputs": len(set(outputs))
        }

        if stop_api:
            break

    if stop_api:
        break

results["creative_experiment"] = creative_results


# Task 4: Three bad prompts and improved prompts
bad_prompts = [
    (
        "Tell me about data.",
        "Explain data engineering in simple English. Give its meaning and three real-world examples."
    ),
    (
        "Write something about Python.",
        "Act as a Python teacher. Explain Python in five simple points and provide one beginner code example."
    ),
    (
        "Classify this feedback.",
        "Classify the feedback as Positive, Negative or Neutral. Feedback: The delivery was late and customer support did not respond. Give one short reason."
    )
]

print("\nTesting bad and improved prompts...")

prompt_results = []

for bad, good in bad_prompts:

    print("\nBad prompt:", bad)

    bad_answer = ask_ai(bad)
    good_answer = ask_ai(good)

    prompt_results.append({
        "bad_prompt": bad,
        "bad_answer": bad_answer,
        "improved_prompt": good,
        "improved_answer": good_answer
    })

    print("Bad answer:", bad_answer)
    print("Improved answer:", good_answer)

    if stop_api:
        break

results["prompt_improvement"] = prompt_results


# Save all results
with open(OUTPUT / "task4_results.json", "w", encoding="utf-8") as file:
    json.dump(results, file, indent=4, ensure_ascii=False)

with open(OUTPUT / "task4_report.txt", "w", encoding="utf-8") as file:

    file.write("WEEK 4 TASK 4 - PROMPT ENGINEERING TOOLKIT\n")
    file.write("=" * 45 + "\n")

    file.write("\nTICKET ACCURACY\n")

    for version, score in ticket_scores.items():
        file.write(
            f"{version}: {score['correct']}/15 "
            f"({score['accuracy']}%)\n"
        )

    file.write("\nRESUME JSON VALIDATION\n")
    file.write(f"Without JSON mode: {invalid1}/5 invalid\n")
    file.write(f"With JSON mode: {invalid2}/5 invalid\n")

    file.write("\nREASONING TEST\n")

    for mode, data in reasoning_results.items():
        file.write(
            f"{mode}: {data['correct']}/{data['total']}\n"
        )

    file.write("\nCREATIVE EXPERIMENT\n")

    for key, data in creative_results.items():
        file.write(
            f"{key}: {len(data['runs'])} runs, "
            f"{data['unique_outputs']} unique outputs\n"
        )

    file.write("\nAPI status: ")
    file.write("Quota exceeded" if stop_api else "Completed without quota error")

    file.write("\n\nTask 4 execution finished.\n")


with open(OUTPUT / "resume_extraction.json", "w", encoding="utf-8") as file:
    json.dump(
        results["resume_extraction"],
        file,
        indent=4,
        ensure_ascii=False
    )

with open(OUTPUT / "creative_results.txt", "w", encoding="utf-8") as file:
    for key, data in creative_results.items():
        file.write("\n" + key + "\n")
        for i, answer in enumerate(data["runs"], 1):
            file.write(f"\nRun {i}: {answer}\n")


print("\nAll available results saved in:", OUTPUT.resolve())

if stop_api:
    print("Some tests remain incomplete because the API quota was exceeded.")
else:
    print("Task 4 execution completed. Check the result files.")

