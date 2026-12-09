"""Command-line interface for training, validation, inference, and merging."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import yaml

from .config import DEFAULT_MODEL_REVISION, ModelSettings, load_config
from .data import load_datasets, validate_dataset
from .inference import transcribe_audio
from .model import merge_adapter
from .training import parse_resume, run_training


def _add_config_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config", required=True, help="Path to an experiment YAML file.")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cohere-transcribe-finetune",
        description="LoRA/QLoRA fine-tuning for Cohere Transcribe 2.0.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    train = subparsers.add_parser("train", help="Fine-tune a model from YAML.")
    _add_config_argument(train)
    train.add_argument(
        "--resume",
        metavar="PATH_OR_AUTO",
        help="Resume from a checkpoint directory, or use 'auto' for the latest checkpoint.",
    )

    validate_config = subparsers.add_parser("validate-config", help="Validate and print resolved YAML.")
    _add_config_argument(validate_config)

    validate_data = subparsers.add_parser("validate-data", help="Validate JSONL rows and every audio header.")
    _add_config_argument(validate_data)

    transcribe = subparsers.add_parser("transcribe", help="Transcribe audio with an optional LoRA adapter.")
    transcribe.add_argument("--audio", nargs="+", required=True, help="Local audio paths or URLs.")
    transcribe.add_argument("--adapter", help="Local PEFT adapter directory or Hub adapter ID.")
    transcribe.add_argument("--base-model", default="CohereLabs/cohere-transcribe-2.0")
    transcribe.add_argument("--revision", default=DEFAULT_MODEL_REVISION)
    transcribe.add_argument("--language", default="en", help="A supported language code or 'auto'.")
    transcribe.add_argument("--transcript-mode", choices=["verbatim", "clean"], default="verbatim")
    transcribe.add_argument("--dtype", choices=["auto", "float32", "float16", "bfloat16"], default="auto")
    transcribe.add_argument("--device", default="auto", help="auto, cpu, cuda, cuda:N, or mps.")
    transcribe.add_argument("--max-new-tokens", type=int, default=448)
    transcribe.add_argument("--num-beams", type=int, default=1)

    merge = subparsers.add_parser("merge", help="Merge an adapter into an unquantized base model.")
    merge.add_argument("--adapter", required=True, help="Local PEFT adapter directory or Hub adapter ID.")
    merge.add_argument("--output-dir", required=True)
    merge.add_argument("--base-model", default="CohereLabs/cohere-transcribe-2.0")
    merge.add_argument("--revision", default=DEFAULT_MODEL_REVISION)
    merge.add_argument("--dtype", choices=["auto", "float32", "float16", "bfloat16"], default="auto")
    merge.add_argument("--safe-merge", action="store_true", help="Check for NaNs while merging.")
    return parser


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = build_parser().parse_args(argv)

    if args.command == "train":
        config = load_config(args.config)
        metrics = run_training(config, resume_from_checkpoint=parse_resume(args.resume))
        print(json.dumps(metrics, indent=2, ensure_ascii=False))
        return 0

    if args.command == "validate-config":
        config = load_config(args.config)
        print(yaml.safe_dump(config.to_dict(), sort_keys=False, allow_unicode=True), end="")
        return 0

    if args.command == "validate-data":
        config = load_config(args.config)
        train_dataset, eval_dataset = load_datasets(config.data)
        summary = {"train": validate_dataset(train_dataset)}
        if eval_dataset is not None:
            summary["eval"] = validate_dataset(eval_dataset)
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return 0

    if args.command == "transcribe":
        texts = transcribe_audio(
            audio=args.audio,
            base_model=args.base_model,
            adapter_path=args.adapter,
            language=args.language,
            transcript_mode=args.transcript_mode,
            dtype=args.dtype,
            device=args.device,
            revision=args.revision,
            max_new_tokens=args.max_new_tokens,
            num_beams=args.num_beams,
        )
        for audio, text in zip(args.audio, texts, strict=True):
            print(text if len(args.audio) == 1 else f"{audio}\t{text}")
        return 0

    if args.command == "merge":
        merge_adapter(
            ModelSettings(name=args.base_model, revision=args.revision, dtype=args.dtype),
            adapter_path=args.adapter,
            output_dir=args.output_dir,
            safe_merge=args.safe_merge,
        )
        print(f"Merged model saved to {Path(args.output_dir).expanduser().resolve()}")
        return 0

    raise AssertionError(f"Unhandled command: {args.command}")


if __name__ == "__main__":
    raise SystemExit(main())
