# Copy to run/config.sh (git-ignored) and edit. Every value can also be given as an environment variable.
VP_PY="${VP_PY:-python3}"                                        # python of the environment that has SGLang 0.5.19
VP_MODEL="${VP_MODEL:-Qwen/Qwen3-30B-A3B-Instruct-2507-FP8}"     # local directory or Hugging Face id
VP_DRAFT="${VP_DRAFT:-lmsys/SGLang-EAGLE3-Qwen3-30B-A3B-Instruct-2507-SpecForge-Nex}"   # only for the *S arms
VP_WORK="${VP_WORK:-$HOME/vpower-work}"                          # build products, prompts, caches, results
VP_PORT="${VP_PORT:-30000}"
# VP_CPUS_SERVER=0-7  VP_CPUS_CLIENT=8,9                         # optional pinning (the recorded runs used 8 + 2 cores)
