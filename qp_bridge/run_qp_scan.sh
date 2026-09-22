#!/usr/bin/env bash
# Drive Quantum Package over the R-scan written by make_xyz.py:
#   create EZFIO -> SCF -> FCI (CIPSI, converge to ~FCI) -> dump MO-basis 1-/2-RDM.
# The .1rdm.dat/.2rdm.dat land next to each geometry's EZFIO and are consumed by
# qp_rdm.py, which does the natural-orbital rotation in Python.
#
# Prerequisite: the dump programs must be built into qp2 once:
#   cp print_1rdm.irp.f print_2rdm.irp.f  $QP_ROOT/src/two_body_rdm/   # if missing
#   cd $QP_ROOT && ninja
#
# Usage (qp must be on PATH -- source $QP_ROOT/quantum_package.rc first):
#   bash run_qp_scan.sh <mol>_qp
#
# One failing geometry is logged and skipped, not fatal.
# Env overrides: QP_NDET_MAX (default 1000000).
set -uo pipefail

BASE="${1:?pass the <mol>_qp directory created by make_xyz.py}"
MANIFEST="$BASE/manifest.txt"
[[ -f "$MANIFEST" ]] || { echo "no manifest at $MANIFEST"; exit 1; }
command -v qp >/dev/null || { echo "qp not on PATH; source \$QP_ROOT/quantum_package.rc first"; exit 1; }

# QP basis files are lowercase (data/basis/); normalize e.g. cc-pVDZ -> cc-pvdz.
BASIS="$(sed -n 's/^# basis //p' "$MANIFEST" | tr '[:upper:]' '[:lower:]')"
NDET="${QP_NDET_MAX:-1000000}"
FAILLOG="$BASE/failures.txt"; : > "$FAILLOG"
echo "basis=$BASIS  n_det_max=$NDET  base=$BASE"

run_one() {
  local rtag="$1" xyz="$2" gdir ez
  gdir="$BASE/$rtag"; mkdir -p "$gdir"; ez="$gdir/mol.ezfio"
  rm -rf "$ez"
  qp create_ezfio -b "$BASIS" -m 1 "$xyz" -o "$ez"  || return 1
  qp set_file "$ez"                                  || return 1
  qp run scf        > "$gdir/scf.out"        2>&1    || return 2
  qp set determinants n_det_max "$NDET"              || return 2
  qp run fci        > "$gdir/fci.out"        2>&1    || return 3
  qp run print_1rdm > "$gdir/print_1rdm.out" 2>&1    || return 4
  qp run print_2rdm > "$gdir/print_2rdm.out" 2>&1    || return 5
  grep -iE "E +=|Energy of state|E\(FCI\)|E_pt2|PT2" "$gdir/fci.out" | tail -8 \
      > "$gdir/energy.txt" 2>/dev/null || true
  return 0
}

n_ok=0; n_fail=0
while read -r rtag R xyz; do
  [[ "$rtag" == \#* || -z "${rtag:-}" ]] && continue
  echo "=== R=$R  ($rtag) ==="
  if run_one "$rtag" "$xyz"; then
    n_ok=$((n_ok + 1))
  else
    code=$?; n_fail=$((n_fail + 1))
    echo "  FAILED (stage $code) -- see $BASE/$rtag/*.out"
    echo "$rtag $R stage=$code" >> "$FAILLOG"
  fi
done < "$MANIFEST"

echo "Done: $n_ok ok, $n_fail failed. Dumps at $BASE/<rtag>/mol.ezfio.{1,2}rdm.dat"
[[ $n_fail -gt 0 ]] && echo "Failures logged to $FAILLOG"
echo "Next (python env): python qp_bridge/qp_rdm.py $BASE"
