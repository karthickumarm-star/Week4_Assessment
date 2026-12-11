
# AI Resume Analyzer

## Project Description
This project is an AI Resume Analyzer.
It helps to analyze resumes and extract important information and skills using an LLM.

## Features
- Upload resume PDF files
- Extract resume information
- Identify technical skills
- Generate structured JSON output
- Evaluate resume details

## Project Structure

- Resumes - Contains sample resumes
- prompts - Contains prompt files
- extracted_results - Stores extracted results
- resume_schema.json - JSON output format
- Python files - Project implementation

## Requirements

- Python 3
- Required Python libraries
- Gemini API Key

## Architecture

The AI Resume Analyzer works in the following steps:

1. User uploads a resume PDF file.
2. The system reads the resume content.
3. The extracted text is sent to the LLM.
4. The LLM identifies candidate details and technical skills.
5. The extracted information is converted into structured JSON.
6. The system evaluates the resume based on the extracted information.
7. The final result is displayed to the user.

## Setup

1. Clone the repository.
2. Open the project folder.
3. Install the required libraries.
4. Add your Gemini API key in the environment file.

## Run Project

Run the Python file using:

python filename.py

## Example Output

{
  "name": "Sample Candidate",
  "skills": ["Python", "SQL", "Machine Learning"]
}

## Limitations

- AI may sometimes extract incorrect information.
- Results depend on resume quality.
- LLM output may not always be accurate.
- Human verification is recommended.

## Fairness Note

The system evaluates resume information based on extracted skills.
It should not make final hiring decisions automatically.

## Conclusion

This project demonstrates how LLM can be used for resume analysis and skill extraction.
