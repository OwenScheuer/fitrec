#!/usr/bin/env bash
# Check the raw FitRec files against the SHA-256 hashes recorded when the pipeline first ran.
set -euo pipefail
cd "$(dirname "$0")/.."
RAW="${1:-data/raw}"

status=0
while read -r expected name; do
  actual=$(shasum -a 256 "$RAW/$name" | cut -d' ' -f1)
  if [[ "$actual" == "$expected" ]]; then
    echo "ok        $name"
  else
    echo "MISMATCH  $name ($actual)"
    status=1
  fi
done <<'EOF'
31a49f8ec2fa5d038983e7b3bfe35f5f7eabee581180c803023f011f046681b9 endomondoHR.json.gz
fb6956c506aa068f2f7d2a64478a286b5d663e45052caca1020988cffc475b6f endomondoMeta.json.gz
EOF
exit $status
