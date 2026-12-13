# Local development runs DDP on CPU with gloo. Activate the venv first.
NPROC ?= 4
MODEL ?= tiny
STEPS ?= 50
RUN   ?= runs/demo
PORT  ?= 29511
LOOPBACK := $(if $(filter Darwin,$(shell uname)),lo0,lo)

# c10d rendezvous pinned to 127.0.0.1: --standalone can hang on macOS when the
# hostname does not resolve cleanly, and static rendezvous (--master_addr)
# is unreliable across restarts.
TORCHRUN = GLOO_SOCKET_IFNAME=$(LOOPBACK) torchrun --nnodes=1 --nproc_per_node=$(NPROC) \
	--rdzv-backend=c10d --rdzv-endpoint=127.0.0.1:$(PORT) --local-addr=127.0.0.1

.PHONY: test demo demo-crash campaign

test:
	pytest -q

demo:
	rm -rf $(RUN)
	$(TORCHRUN) examples/train_gpt.py --model $(MODEL) --steps $(STEPS) --log-dir $(RUN)
	gpuscope summarize $(RUN)
	gpuscope diagnose $(RUN)
	gpuscope report $(RUN)

# Kill rank 1 at step 35; torchrun restarts and training resumes from step 30.
demo-crash:
	rm -rf $(RUN)-crash
	GPUSCOPE_FAULT="crash:rank=1:step=35" $(TORCHRUN) --max-restarts=2 \
		examples/train_gpt.py --model $(MODEL) --steps 60 --ckpt-every 10 --log-dir $(RUN)-crash
	gpuscope summarize $(RUN)-crash
	gpuscope diagnose $(RUN)-crash
	gpuscope report $(RUN)-crash

# Randomized fault injection, then score diagnosis against ground truth.
campaign:
	python experiments/campaign.py --runs 40 --out runs/campaign
	python experiments/score.py runs/campaign --json runs/campaign/results.json
