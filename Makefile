# MODEL_ID ?= nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-NVFP4
# MODEL_ID ?= nvidia/NVIDIA-Nemotron-3-Nano-4B-FP8
# MODEL_ID ?= Qwen/Qwen2.5-3B-Instruct
# MODEL_ID ?= nvidia/Qwen3.6-35B-A3B-NVFP4
# MODEL_ID ?= nvidia/Llama-3.1-8B-Instruct-NVFP4
# MODEL_ID ?= nvidia/Llama-3.1-8B-Instruct-FP8
# MODEL_ID ?= meta-llama/Llama-3.1-8B-Instruct
# MODEL_ID ?= nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4
# MODEL_ID ?= nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4
# MODEL_ID ?= nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB
MODEL_ID   ?= nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4
# MODEL_DIR=<path> runs a checkpoint that is already on disk somewhere else.
MODEL_DIR  ?= models/$(notdir $(MODEL_ID))

VENV       := .venv
PY         := $(VENV)/bin/python3
PIP        := $(VENV)/bin/pip
# ROUND_ACTIVATIONS=1 passes --round-activations (activations rounded to NVFP4).
ROUND_ACTIVATIONS ?=
# NO_FP8_KERNELS=1 passes --no-fp8-kernels (FP8 weights expanded to BF16).
NO_FP8_KERNELS ?=
# Nemotron 3.5 Bolt runs its IQ2_XXS experts, NVFP4 Mamba projections and
# one-token block steps on txgsync's model file, downloaded from its repository.
# BOLT_FILE_REV=<commit, tag or branch> selects another revision of it.
BOLT_FILE_REPO ?= txgsync/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB-MLX
BOLT_FILE_REV  ?=
BOLT_FILE      := third_party/nemotron_bolt.py
BOLT           := $(findstring Bolt,$(MODEL_ID) $(MODEL_DIR))
RUN        := $(VENV)/bin/nvfp4-stream --verbose $(if $(ROUND_ACTIVATIONS),--round-activations) \
	$(if $(NO_FP8_KERNELS),--no-fp8-kernels) $(if $(BOLT),--model-file $(BOLT_FILE))

MLX_LM_DIR := mlx-lm
EXPERT_BUDGET_GIB := 8
RERUN_COMPILED ?= 2
RERUN_INTERPRETED ?= 2
# GSM8K_LIMIT=<n> scores the first n of the 1,319 GSM8K test questions.
GSM8K_LIMIT ?=

PROMPT_TEST  := What is the capital of Austria?
PROMPT_ESSAY := Write a 500-word essay about the beauty of Austria and its capital city.

# What a target that runs the model needs. The checkpoint is fetched only when
# MODEL_DIR holds none; `make download` always resumes or refreshes it.
READY := install patch $(if $(BOLT),$(BOLT_FILE)) $(MODEL_DIR)/config.json

.PHONY: download model install patch unit-test test-bolt test test-compile \
	test-compile-model run run-compile run-compile-model all metal-bench \
	cpu-bench gsm8k clean

# `make model` is an alias of `make download`.
download: $(VENV)/bin/python3
	@mkdir -p $(dir $(MODEL_DIR))
	$(VENV)/bin/hf download $(MODEL_ID) --local-dir $(MODEL_DIR)

model: download

$(MODEL_DIR)/config.json:
	$(MAKE) download

$(VENV)/bin/python3:
	python3 -m venv $(VENV)
	$(PIP) install -q -U pip huggingface_hub

install: $(VENV)/bin/python3
	@if [ ! -d "$(MLX_LM_DIR)" ]; then \
		git clone https://github.com/ml-explore/mlx-lm.git $(MLX_LM_DIR); \
	fi
	$(PIP) install -q -e $(MLX_LM_DIR)
	$(PIP) install -q mlx-vlm
	$(PIP) install -q -e .

$(BOLT_FILE): | $(VENV)/bin/python3
	$(VENV)/bin/hf download $(BOLT_FILE_REPO) $(notdir $(BOLT_FILE)) \
		$(if $(BOLT_FILE_REV),--revision $(BOLT_FILE_REV)) --local-dir $(dir $(BOLT_FILE))

patch:
	@patch="$(abspath patches/mlx-lm-skip-final-lookahead.patch)"; \
		if git -C "$(MLX_LM_DIR)" apply --check "$$patch" 2>/dev/null; then \
			git -C "$(MLX_LM_DIR)" apply "$$patch" || exit 1; \
		elif git -C "$(MLX_LM_DIR)" apply --reverse --check "$$patch" 2>/dev/null; then \
			echo "$$patch already applied, skipping"; \
		else \
			git -C "$(MLX_LM_DIR)" apply --check "$$patch"; \
			exit 1; \
		fi

# Offline checks.
unit-test: install
	$(PY) tests/test_cli.py
	$(PY) tests/test_resident.py
	$(PY) tests/test_compile_model.py

# Five-shot GSM8K accuracy with lm-eval, one question at a time, thinking off.
# Writes eval-results/gsm8k-<checkpoint>.json and the per-question samples.
gsm8k: $(READY)
	$(PIP) install -q -e ".[eval]"
	$(PY) tests/test_evaluate.py
	$(VENV)/bin/nvfp4-eval --model $(MODEL_DIR) \
		--expert-budget-gib $(EXPERT_BUDGET_GIB) \
		$(if $(GSM8K_LIMIT),--limit $(GSM8K_LIMIT)) \
		$(if $(ROUND_ACTIVATIONS),--round-activations) \
		$(if $(NO_FP8_KERNELS),--no-fp8-kernels) \
		$(if $(BOLT),--model-file $(BOLT_FILE))

# The Bolt layout on a small generated checkpoint. Needs the model file.
test-bolt: install patch $(BOLT_FILE)
	$(PY) tests/test_bolt.py $(BOLT_FILE)

test: unit-test $(if $(BOLT),test-bolt) $(READY)
	$(RUN) --model $(MODEL_DIR) --expert-budget-gib $(EXPERT_BUDGET_GIB) \
		--device metal --prompt "$(PROMPT_TEST)" --max-tokens 50

test-compile: $(READY)
	$(RUN) --model $(MODEL_DIR) --expert-budget-gib $(EXPERT_BUDGET_GIB) \
		--device metal --compile --prompt "$(PROMPT_TEST)" --max-tokens 50

# Whole-model compile: checkpoints whose experts are resident.
test-compile-model: $(READY)
	$(RUN) --model $(MODEL_DIR) --expert-budget-gib $(EXPERT_BUDGET_GIB) \
		--device metal --compile-model --prompt "$(PROMPT_TEST)" --max-tokens 50

run: $(READY)
	$(RUN) --model $(MODEL_DIR) --expert-budget-gib $(EXPERT_BUDGET_GIB) \
		--device metal --quiet-inference --expert-stats \
		--runs $(RERUN_INTERPRETED) \
		--stats-output interpreted-runs.json \
		--prompt "$(PROMPT_ESSAY)" --max-tokens 500

run-compile: $(READY)
	$(RUN) --model $(MODEL_DIR) --expert-budget-gib $(EXPERT_BUDGET_GIB) \
		--device metal --compile --quiet-inference --expert-stats \
		--runs $(RERUN_COMPILED) \
		--stats-output compile-runs.json \
		--prompt "$(PROMPT_ESSAY)" --max-tokens 500

run-compile-model: $(READY)
	$(RUN) --model $(MODEL_DIR) --expert-budget-gib $(EXPERT_BUDGET_GIB) \
		--device metal --compile-model --quiet-inference --expert-stats \
		--runs $(RERUN_COMPILED) \
		--stats-output compile-model-runs.json \
		--prompt "$(PROMPT_ESSAY)" --max-tokens 500

metal-bench: $(READY)
	$(RUN) --model $(MODEL_DIR) --expert-budget-gib $(EXPERT_BUDGET_GIB) \
		--device metal --prompt "$(PROMPT_ESSAY)" --max-tokens 500

cpu-bench: $(READY)
	$(RUN) --model $(MODEL_DIR) --expert-budget-gib $(EXPERT_BUDGET_GIB) \
		--device cpu --prompt "$(PROMPT_TEST)" --max-tokens 50

all: test metal-bench cpu-bench

clean:
	rm -rf $(VENV)
