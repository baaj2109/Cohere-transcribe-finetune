.DEFAULT_GOAL := help

UV ?= uv
VENV ?= .venv
PYTHON := $(VENV)/bin/python
CONFIG ?= configs/lora.yaml
RESUME ?=
RESUME_ARG = $(if $(strip $(RESUME)),--resume $(RESUME),)
NUM_PROCESSES ?= 2
MIXED_PRECISION ?= bf16
ADAPTER ?= outputs/lora
BASE_MODEL ?= CohereLabs/cohere-transcribe-2.0
AUDIO ?= data/example.wav
LANGUAGE ?= en
TRANSCRIPT_MODE ?= verbatim
DTYPE ?= auto
DEVICE ?= auto
MERGED_DIR ?= outputs/merged

.PHONY: help setup setup-qlora setup-wandb setup-all check-venv validate-config validate-data \
	test coverage lint format format-check check train train-lora train-qlora \
	train-multi infer infer-base merge clean

help:
	@echo "Setup:             make setup | make setup-qlora"
	@echo "With W&B:          make setup-wandb | make setup-all (QLoRA + W&B)"
	@echo "Validate:          make validate-config CONFIG=configs/lora.yaml"
	@echo "                   make validate-data CONFIG=configs/lora.yaml"
	@echo "Train:             make train-lora | make train-qlora"
	@echo "Custom training:   make train CONFIG=configs/my.yaml"
	@echo "Resume:            make train-lora RESUME=auto"
	@echo "Multi-GPU:         make train-multi CONFIG=configs/qlora.yaml NUM_PROCESSES=2"
	@echo "Inference:         make infer ADAPTER=outputs/lora AUDIO=data/example.wav LANGUAGE=en"
	@echo "Base inference:    make infer-base AUDIO=data/example.wav LANGUAGE=zh"
	@echo "Merge adapter:     make merge ADAPTER=outputs/lora MERGED_DIR=outputs/merged"
	@echo "Quality checks:    make check | make coverage"
	@echo "Format code:       make format"

$(PYTHON):
	$(UV) venv --python 3.11 $(VENV)

setup: $(PYTHON)
	$(UV) pip install --python $(PYTHON) -e ".[dev]"

setup-qlora: $(PYTHON)
	$(UV) pip install --python $(PYTHON) -e ".[dev,qlora]"

setup-wandb: $(PYTHON)
	$(UV) pip install --python $(PYTHON) -e ".[dev,wandb]"

setup-all: $(PYTHON)
	$(UV) pip install --python $(PYTHON) -e ".[dev,qlora,wandb]"

check-venv:
	@test -x "$(PYTHON)" || { echo "Missing $(PYTHON). Run 'make setup' first."; exit 1; }

validate-config: check-venv
	$(PYTHON) -m cohere_transcribe_finetune.cli validate-config --config "$(CONFIG)"

validate-data: check-venv
	$(PYTHON) -m cohere_transcribe_finetune.cli validate-data --config "$(CONFIG)"

test: check-venv
	$(PYTHON) -m pytest

coverage: check-venv
	$(PYTHON) -m pytest --cov=cohere_transcribe_finetune --cov-report=term-missing --cov-report=html

lint: check-venv
	$(PYTHON) -m ruff check src tests
	$(PYTHON) -m ruff format --check src tests

format: check-venv
	$(PYTHON) -m ruff check --fix src tests
	$(PYTHON) -m ruff format src tests

format-check: check-venv
	$(PYTHON) -m ruff format --check src tests

check: lint test validate-config

train: check-venv
	$(PYTHON) -m cohere_transcribe_finetune.cli train --config "$(CONFIG)" $(RESUME_ARG)

train-lora: check-venv
	$(PYTHON) -m cohere_transcribe_finetune.cli train --config configs/lora.yaml $(RESUME_ARG)

train-qlora: check-venv
	$(PYTHON) -m cohere_transcribe_finetune.cli train --config configs/qlora.yaml $(RESUME_ARG)

train-multi: check-venv
	$(PYTHON) -m accelerate.commands.launch --multi_gpu \
		--num_processes=$(NUM_PROCESSES) --mixed_precision=$(MIXED_PRECISION) \
		--module cohere_transcribe_finetune.cli train --config "$(CONFIG)" $(RESUME_ARG)

infer: check-venv
	$(PYTHON) -m cohere_transcribe_finetune.cli transcribe \
		--base-model "$(BASE_MODEL)" --adapter "$(ADAPTER)" --audio "$(AUDIO)" \
		--language "$(LANGUAGE)" --transcript-mode "$(TRANSCRIPT_MODE)" \
		--dtype "$(DTYPE)" --device "$(DEVICE)"

infer-base: check-venv
	$(PYTHON) -m cohere_transcribe_finetune.cli transcribe \
		--base-model "$(BASE_MODEL)" --audio "$(AUDIO)" --language "$(LANGUAGE)" \
		--transcript-mode "$(TRANSCRIPT_MODE)" --dtype "$(DTYPE)" --device "$(DEVICE)"

merge: check-venv
	$(PYTHON) -m cohere_transcribe_finetune.cli merge \
		--base-model "$(BASE_MODEL)" --adapter "$(ADAPTER)" \
		--output-dir "$(MERGED_DIR)" --dtype "$(DTYPE)"

clean:
	rm -rf .pytest_cache .ruff_cache htmlcov
	find src tests -type d -name __pycache__ -prune -exec rm -rf {} +
