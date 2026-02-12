#!/usr/bin/env bash
set -euo pipefail

# Make *.csv globs disappear instead of staying literal when no match
shopt -s nullglob

echo "=== Checking for missing outputs ==="

for i in $(seq 0 2575); do
    file="hall_of_fame_output${i}.csv"
    if [[ ! -f "$file" ]]; then
        echo "Missing equation for output $i"
    fi
done

# Collect all hall_of_fame_output*.csv files
files=(hall_of_fame_output*.csv)

if ((${#files[@]} == 0)); then
    echo "No hall_of_fame_output*.csv files found in this directory." >&2
    exit 1
fi

echo "=== Top 10 highest per-file minimal Loss ==="

# Step 1: print "min_loss filename" for each file
per_file_mins=$(
  for f in "${files[@]}"; do
    min=$(awk -F',' '
      function trim(s) { sub(/^[ \t\r"]+/, "", s); sub(/[ \t\r"]+$/, "", s); return s }

      FNR==1 {
        c = 0
        for (i = 1; i <= NF; i++) {
          h = trim($i)
          if (h == "Loss") c = i
        }
        next
      }

      c == 0 { next }

      {
        v = trim($c)

        # Skip blanks and non-finite tokens
        if (v == "" || v ~ /^(nan|inf|-inf)$/i) next

        # Accept numeric, including scientific notation
        if (v !~ /^[-+]?[0-9]*\.?[0-9]+([eE][-+]?[0-9]+)?$/) next

        v += 0
        if (!has_min || v < min) { min = v; has_min = 1 }
      }

      END { if (has_min) print min }
    ' "$f")

    [[ -n "$min" ]] && echo "$min $f"
  done
)

# Step 2: Sort descending numerically *with scientific notation support*
# Prefer GNU sort -g if available, else use an awk fallback.
if sort -g </dev/null &>/dev/null; then
  # -g handles scientific notation correctly
  printf "%s\n" "$per_file_mins" | sort -g -r | head -10
else
  # Portable fallback: awk sorts by numeric value itself
  printf "%s\n" "$per_file_mins" | awk '
    { v=$1+0; a[NR]=v; line[NR]=$0 }
    END {
      # selection sort for top 10 (NR can be big, but 10 is tiny)
      k = (NR < 10 ? NR : 10)
      for (i=1; i<=k; i++) {
        best = 0
        for (j=1; j<=NR; j++) {
          if (!(j in used) && (best==0 || a[j] > a[best])) best = j
        }
        used[best]=1
        print line[best]
      }
    }
  '
fi
