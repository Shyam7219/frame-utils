# Sourced by kaggle-run jobs.  Usage:  kg <acc 1-4> <kaggle CLI args...>
# Also: python with  sys.argv=['x','--v11']; sys.path.insert(0,'train'); import orchestrator as o  (keys come from env).
# $OUT = this job's result folder (keep files small: <2 MB each, JSON/MD/log tails; no images, no models).
kg() {  # kg <acc> <args>; KUSER1..4 placeholders -> real names (secrets KAGGLE_n_USER); push dirs copied with metadata filled
  local n=$1; shift; local a=() x pd=""
  for x in "$@"; do for i in 1 2 3 4; do x="${x//KUSER$i/$(printenv KAGGLE_${i}_USER)}"; done; a+=("$x"); done
  if [[ " ${a[*]} " =~ " push "|" create "|" version " ]]; then
    for i in "${!a[@]}"; do if [ "${a[$i]}" = "-p" ]; then pd=$(mktemp -d)/k; cp -R "${a[$((i+1))]}" "$pd"
      for f in "$pd"/*metadata.json; do [ -f "$f" ] || continue; for j in 1 2 3 4; do sed -i.bak "s/KUSER$j/$(printenv KAGGLE_${j}_USER)/g" "$f"; done; rm -f "$f.bak"; done
      a[$((i+1))]="$pd"; fi; done
  fi
  KAGGLE_API_TOKEN="$(printenv KAGGLE_${n}_KEY)" kaggle "${a[@]}"; }
