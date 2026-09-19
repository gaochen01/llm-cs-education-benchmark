"""Command-line entry point for the original model evaluators."""
import argparse
import importlib
import os
from pathlib import Path

PROVIDERS = {
    "chatgpt": ("models.ChatGPT", "chatgpt_client", "ChatGPTClientWithRole", "OPENAI_API_KEY"),
    "deepseek": ("models.DeepSeek", "deepseek_client", "DeepSeekClientWithRole", "DEEPSEEK_API_KEY"),
    "qwen": ("models.QW", "qwen_client", "QwenClientWithRole", "DASHSCOPE_API_KEY"),
    "llama": ("models.Llama", "llama_client", "LlamaClientWithRole", "OPENROUTER_API_KEY"),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provider", choices=PROVIDERS, required=True)
    parser.add_argument("--task", choices=("exam", "difficulty"), default="exam")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--answers", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--question-type", choices=("single", "multiple"), default="single")
    parser.add_argument("--model", help="Override the model ID in the original client")
    parser.add_argument("--dry-run", action="store_true", help="Validate paths without importing API clients or calling models")
    args = parser.parse_args()
    if args.task == "exam" and args.answers is None:
        parser.error("--answers is required for exam evaluation")
    inputs = [args.input] + ([args.answers] if args.task == "exam" else [])
    for path in inputs:
        if not path.is_file() or path.suffix.lower() != ".xlsx":
            parser.error(f"Expected an existing .xlsx input: {path}")
    if args.output.suffix.lower() != ".xlsx":
        parser.error("--output must end with .xlsx")
    if args.output.resolve() in [p.resolve() for p in inputs]:
        parser.error("Output must be different from input files")
    package, module, class_name, key_env = PROVIDERS[args.provider]
    if args.dry_run:
        print(f"Paths OK; task={args.task}; provider={args.provider}; credential variable={key_env}")
        print("No workbook contents inspected and no API request sent.")
        return
    key = os.environ.get(key_env)
    if not key:
        parser.error(f"Set environment variable {key_env}")
    client_class = getattr(importlib.import_module(f"{package}.{module}"), class_name)
    client = client_class(api_key=key)
    if args.model:
        client.model_name = args.model
    args.output.resolve().parent.mkdir(parents=True, exist_ok=True)
    if args.task == "exam":
        evaluator_class = importlib.import_module(f"{package}.exam_evaluator").ExamEvaluator
        evaluator_class(client=client, model_name=client.model_name).evaluate(
            input_file=str(args.input.resolve()),
            answers_file=str(args.answers.resolve()),
            output_file=str(args.output.resolve()),
            question_type=args.question_type,
        )
    else:
        evaluator_class = importlib.import_module(f"{package}.difficulty_evaluator").DifficultyEvaluator
        evaluator_class(client=client, model_name=client.model_name).evaluate(
            input_file=str(args.input.resolve()), output_file=str(args.output.resolve())
        )


if __name__ == "__main__":
    main()
