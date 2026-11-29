#!/usr/bin/env bash
# Pushes one private Kaggle script kernel per dataset part. Each kernel runs on Kaggle,
# downloads its part from the original source, and saves it as notebook output.
# Usage: bash push_all.sh [part ...]   (no args = all parts)

set -eu
HERE="$(cd "$(dirname "$0")" && pwd)"
USER_NAME="$(python -c "import json,os;print(json.load(open(os.path.expanduser('~/.kaggle/kaggle.json')))['username'])")"
PARTS=("$@")
if [ ${#PARTS[@]} -eq 0 ]; then PARTS=(karaone-1 karaone-2 karaone-3 karaone-4 asu-innerspeech); fi

for part in "${PARTS[@]}"; do
  slug="eeg-pull-$part"
  dir="$HERE/build/$slug"
  mkdir -p "$dir"
  sed "s/__PART__/$part/" "$HERE/pull.py" > "$dir/pull.py"
  cat > "$dir/kernel-metadata.json" <<EOF
{
  "id": "$USER_NAME/$slug",
  "title": "$slug",
  "code_file": "pull.py",
  "language": "python",
  "kernel_type": "script",
  "is_private": true,
  "enable_gpu": false,
  "enable_internet": true,
  "dataset_sources": [],
  "competition_sources": [],
  "kernel_sources": []
}
EOF
  python -m kaggle kernels push -p "$dir"
done
