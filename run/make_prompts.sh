#!/bin/bash
# Build the prompt files (real English prose taken from the docs inside the Python environment; nothing is downloaded except
# the tokenizer). 16 slices x 1000 prompts per workload. The text depends on the installed packages, so another machine gets
# the same lengths but different text from the recorded runs: compare arms with each other, not with our absolute numbers.
. "$(dirname "${BASH_SOURCE[0]}")/common.sh"
mkdir -p "$PROMPTS/tmp" || die "cannot create $PROMPTS"
ls "$PROMPTS"/x3_pool_*.json > /dev/null 2>&1 && die "$PROMPTS already has prompt files; move them away to rebuild"
SP=$("$VP_PY" -c 'import sglang, os; print(os.path.dirname(os.path.dirname(sglang.__file__)))') || die "cannot import sglang with $VP_PY"
"$VP_PY" "$REPO/src/pd/x3_textset.py" "$SP" "$PROMPTS/tmp/passages.json" 1000000 || die "passages"
"$VP_PY" "$REPO/src/pd/x3_textlen.py" "$PROMPTS/tmp/passages.json" "$VP_MODEL" "$PROMPTS/tmp/all" 16000 || die "prompts"
"$VP_PY" "$REPO/src/pd/x3_pool_extend3.py" "$PROMPTS" "$PROMPTS/tmp/all" || die "slices"
rm -r "$PROMPTS/tmp"
echo "prompts in $PROMPTS"
