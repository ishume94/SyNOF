#!/usr/bin/env bash
set -euo pipefail

# Make *.csv globs disappear instead of staying literal when no match
shopt -s nullglob

echo "=== Checking for missing outputs 0–9999 ==="

for i in $(seq 0 9999); do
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

echo "=== Max of per-file minimal Loss ==="

# Find the maximum over the per-file minima
best_line=$(
    for f in "${files[@]}"; do
        min=$(awk -F',' '
            FNR==1 {
                # Find the "Loss" column
                c = 0
                for (i = 1; i <= NF; i++) {
                    if ($i == "Loss") c = i
                }
                next
            }
            c == 0 { next }  # if no Loss column, skip
            {
                if (!has_min || $c < min) {
                    min = $c
                    has_min = 1
                }
            }
            END {
                if (has_min) print min
            }
        ' "$f")

        # Only print if we got a minimum
        if [[ -n "$min" ]]; then
            echo "$min $f"
        fi
    done | sort -n | tail -1
)

if [[ -n "$best_line" ]]; then
    echo "$best_line"
else
    echo "Could not compute minima for any file."
fi

echo
echo "=== Checking for missing outputs 0–9999 ==="

for i in $(seq 0 9999); do
    file="hall_of_fame_output${i}.csv"
    if [[ ! -f "$file" ]]; then
        echo "Missing equation for output $i"
    fi
done

