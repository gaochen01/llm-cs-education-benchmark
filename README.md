# Experiment Code

Code for question answering and difficulty assessment with ChatGPT, DeepSeek, Qwen, and Llama, including question preprocessing and result export. Datasets are provided separately by the user.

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

- Questions: an `.xlsx` file with a `question` column and option columns such as `choicesA`, `choicesB`, and `choicesC`.
- Reference answers: an `.xlsx` file with an `answers` column, matching the question rows in count and order. Use concatenated letters for multiple answers, such as `AC`.
- Difficulty assessment requires only the question file.
- Domain prompts are selected using path keywords, including `Java`, `CCNA`, `软考` (Network Engineer), and `非专业` (Office). Keep the appropriate keyword in the input path or update `_get_expert_role` in the model client.

## Preprocessing and Results

Configure input and output paths in the relevant preprocessing script, then run it as a module, for example:

```bash
python -m preprocessing.mask_questions
```

Some preprocessing scripts expect a case-sensitive `Question` column. Masking writes `Smeared_Questions`; place the masked text in the `question` column before evaluation. Translation and topic classification use `DEEPSEEK_API_KEY`.

Results are saved as Excel files containing model answers, correctness, confidence, and classification fields. Difficulty assessment produces difficulty ratings.
