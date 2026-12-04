#!/bin/bash
# Start C2's dev eval as soon as C2 training has saved epoch 1 and its job has exited,
# so the eval queues on gpu.lock without a human or agent having to watch the training.
until [ -f /tmp/ev28/claude/adapters/C2/ep1/adapter_config.json ] && [ -f /tmp/ev28/claude/logs/C2.rc -o -f /tmp/ev28/claude/logs/C2.done ]; do sleep 30; done
bash /tmp/ev28/claude/run_eval_C2.sh
