# Local GPU probe — R284/A2

Observed 2026-11-30 in the assigned checkout at base
`11d03bc0280fa598765744eb6607c105ef37c9d9`. Packet SHA-256:
`0c2cfc958462a71d8021e53b2b61782f8a4b57c51d6093f20209bea675bfac53`
(matches R284's assignment record). D-019 was read with `gh pr diff 719`.

**Decision: not served.** This container cannot establish that any GPU is free:
NVML fails and every NVIDIA device refuses opening. This does not establish that
physical GPUs are unavailable or busy. No model was loaded, swapped or downloaded;
no server was started. No request was made to the LAN gateway or its priority-window
cards. CPU inference is excluded by D-019. No keys or corpus text were read.

## Live probe evidence

Commands ran from this checkout. The execution sandbox itself initially failed with
`bwrap: No permissions to create a new namespace, likely because the kernel does not allow non-privileged user namespaces.`
Probes were then run outside that sandbox, still inside the existing container.

| Command / probe | Observed result |
| --- | --- |
| `hostname -I` | One container address, distinct from the priority-window gateway. |
| `nvidia-smi` | Exit 255: `Failed to initialize NVML: Unknown Error`. |
| `nvidia-smi --query-gpu=index,name,memory.total,memory.used,utilization.gpu --format=csv` | Exit 255, same exact NVML error. No memory or utilization measurement obtained. |
| `nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv` | Exit 255, same exact NVML error. Process occupancy unknown. |
| Python `glob.glob('/dev/nvidia*')`, then `os.open(path, os.O_RDONLY)` and close on success | 8 nodes: cards 0–4, ctl, uvm and uvm-tools. All 8 fail with `[Errno 1] Operation not permitted`; no successful opens. |
| Python `shutil.which` for `ollama`, `llama-server`, `llama-cli`, `vllm`, `docker`, `podman` | Only Docker found, `/usr/bin/docker`. |
| `docker info --format '{{.ServerVersion}}'`; `docker image ls --format '{{.Repository}}:{{.Tag}}'` | Both fail: `dial unix /var/run/docker.sock: connect: no such file or directory`. No image inventory available. |
| `timeout 15 docker run --rm --pull=never --gpus all --network none nvidia/cuda:12.4.1-base-ubuntu22.04 nvidia-smi` | Exit 1, same missing Docker socket; no image pulled and no container started. Podman fallback unavailable. |
| `ss -ltnp` | Executable absent. |
| Python read of `/proc/net/tcp` and `/proc/net/tcp6`, filtering state `0A` | 18 IPv4 and 1 IPv6 listener rows at observation time; this does not identify their applications. |
| `ps -eo comm=` filtered for `ollama`, `llama-server`, `vllm` | 0 matching process names each; Python-launched servers may have other names. |
| Proxy-disabled Python `urllib.request` GET `http://127.0.0.1:PORT/v1/models`, timeout 2 seconds, ports 11434, 8080, 8000, 5000 | All 4 refused connection (`[Errno 111] Connection refused`). No identified OpenAI-compatible server on these conventional ports. Other ports unverified. |

## Existing model inventory

Python `os.path.exists` checked `/models`, `/opt/models`, `/root/.ollama/models`,
`/home/dev/.ollama/models`, `/home/dev/.cache/huggingface/hub`,
`/root/.cache/huggingface/hub`, `/work/models`: only the home Hugging Face cache
exists. A recursive `os.walk` over that cache, `/home/dev/.ollama`, `/opt`, and
`/usr/local/bin` counted filenames ending in `.gguf` or `.safetensors`, summing
`os.path.getsize`. Only the cache has matches: 6 files, 6,089,919,654 bytes.
Counts include duplicate weight representations if present; these are not unique
parameter or disk-allocation counts.

| Cached model directory | Matching files | Bytes |
| --- | ---: | ---: |
| `BAAI/bge-m3` | 2 | 2,271,064,456 |
| `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` | 1 | 470,641,600 |
| `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli` | 1 | 870,182,606 |
| `cross-encoder/nli-deberta-v3-base` | 1 | 737,726,552 |
| `yaxili96/FactCG-DeBERTa-v3-Large` | 1 | 1,740,304,440 |

An earlier broader `os.walk` inventory including `/work` did not finish and was
stopped; it supplies no inventory evidence.

These cached families serve embedding/classification purposes; no generative
chat model was identified in this bounded inventory. It is not an exhaustive
inventory of the host filesystem or models hidden outside this container.

## Verification and residuals

The initial system-Python endpoint-contract run executed 4 tests with 2 failures
because `pysbd` was absent. Reusing the existing project dependency environment
read-only resolves this setup issue:

`PATH=/work/embed-write/.venv/bin:$PATH python3 -m unittest discover -s tests -p test_local_endpoint_contract.py`

Result: `Ran 4 tests`, `OK`, exit 0. Synthetic stub only: prelabel, G-02 notes,
G-02 generation and non-loopback rejection are exercised; no real model runs.
TDD introduces no new test because this assignment changes documentation only.
Lint-fix, format, lint, typecheck and build are skipped: all are `n/a` in CLAUDE.md.

Full configured gate: `PATH=/work/embed-write/.venv/bin:$PATH python3 -m unittest discover -s tests`
returned exit 0: `Ran 2265 tests in 62.709s`, `OK (skipped=21)`
(2244 passed, 21 skipped). The existing dependency environment was reused without
modification. The candidate head is recorded in the PR and executor result. No G-01/G-02 research gate ran. A real prelabel smoke call is
**skipped**, with no exit status or parsed label, because no GPU server could be
safely started. PID, port, model, card and stop command are therefore not applicable.
The G-01.4 and g02_generate real-model consumers remain unexercised. Recovery needs
working GPU passthrough/telemetry, a verified free card outside the priority window,
and compatible already-present generative weights plus a serving runtime.
