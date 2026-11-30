# Experiment Code

Code for question answering and difficulty assessment with ChatGPT, DeepSeek, Qwen, and Llama, including question preprocessing and result export. Supply the question and answer workbooks described below to run an evaluation.

## Structure

- `run_evaluation.py`: unified evaluation entry point.
- `models/`: model clients and evaluators.
- `preprocessing/`: question translation, masking, and topic classification.

## Setup

Use Python 3.10 or later. Run commands from the project root.

```bash
python -m venv .venv
```

Activate the environment:

```powershell
# Windows PowerShell
.venv\Scripts\Activate.ps1
```

```bash
# Linux / macOS
source .venv/bin/activate
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

## API Configuration

Set the environment variable for your provider:

| Provider | Environment variable |
|---|---|
| `chatgpt` | `OPENAI_API_KEY` |
| `deepseek` | `DEEPSEEK_API_KEY` |
| `qwen` | `DASHSCOPE_API_KEY` |
| `llama` | `OPENROUTER_API_KEY` |

```powershell
# Windows PowerShell
$env:DEEPSEEK_API_KEY = "YOUR_KEY"
```

```bash
# Linux / macOS
export DEEPSEEK_API_KEY="YOUR_KEY"
```

`.env.example` lists the variable names; it is not loaded automatically.

## Evaluation

Question answering:

```bash
python run_evaluation.py --provider deepseek --input data/Java/questions.xlsx --answers data/Java/answers.xlsx --output result/DeepSeek/exam.xlsx
```

For multiple-choice questions with multiple correct answers, add `--question-type multiple`.

Difficulty assessment:

```bash
python run_evaluation.py --provider deepseek --task difficulty --input data/Java/questions.xlsx --output result/DeepSeek/difficulty.xlsx
```

Use `--model MODEL_ID` to specify a model, or `--help` to see all options. Output filenames include a timestamp.

## Input Format

- Questions: an `.xlsx` file with a `question` column and one column per available option (`choicesA` through `choicesF`). Both question answering and difficulty assessment use the available options.
- Reference answers: an `.xlsx` file with an `answers` column, matching the question rows in count and order. Use concatenated letters for multiple answers, such as `AC`.
- Difficulty assessment requires only the question file.
- Both tasks select the expert role from keywords in the input path. Use `Java` or `OCJP` for Java, `CCNA`, `Network`, or `软考` for networking, and `ICDL`, `Office`, or `非专业` for office software. English keywords are case-insensitive.

## Preprocessing and Results

Configure input and output paths in the relevant preprocessing script, then run it as a module, for example:

```bash
python -m preprocessing.mask_questions
```

Some preprocessing scripts expect a case-sensitive `Question` column. Masking writes `Smeared_Questions`; place the masked text in the `question` column before evaluation. Translation and topic classification use `DEEPSEEK_API_KEY`.

Results are saved as Excel files containing model answers, correctness, confidence, and classification fields. Difficulty ratings range from 1 to 5. If a response gives no interpretable rating, its Excel cell is blank and the item is excluded from the mean. The mean is blank if all ratings are missing.

Translation processes the question and its available options, preserving the remaining columns. If any populated field cannot be recovered after three attempts, the script reports the Excel row and stops before replacing the output workbook. Java topic labels are recorded per question, including unrecognized responses and API failures.

For non-JSON responses, the exam clients look for an explicit final answer before an ordinary answer line. Unreported confidence remains blank. A conflicting final answer is treated as unparseable. Masking preserves code line breaks and indentation. The zero-mask condition retains the original text. Positive masking rates use the literal token `[mask]`.
