# Local development runs DDP on CPU with gloo. Activate the venv first.
NPROC ?= 4
MODEL ?= tiny
STEPS ?= 50
RUN   ?= runs/demo
LOOPBACK := $(if $(filter Darwin,$(shell uname)),lo0,lo)

.PHONY: test demo

test:
	pytest -q

# Explicit 127.0.0.1 rendezvous: --standalone can hang on macOS when the
# hostname does not resolve cleanly.
demo:
	GLOO_SOCKET_IFNAME=$(LOOPBACK) torchrun --nnodes=1 --nproc_per_node=$(NPROC) \
		--master_addr=127.0.0.1 --master_port=29511 \
		examples/train_gpt.py --model $(MODEL) --steps $(STEPS) --log-dir $(RUN)
	gpuscope summarize $(RUN)
