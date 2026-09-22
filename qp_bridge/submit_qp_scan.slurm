#!/bin/bash
#SBATCH --account=def-ravh011
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=03:00:00
#SBATCH --job-name=qp_scan
#SBATCH --output=qp_scan.log

source /home/al3x/scratch/envs/eq2/bin/activate
source /scratch/al3x/qp2/quantum_package.rc

BASE=/scratch/al3x/qp2/qp_bridge/H2_qp      # the <mol>_qp dir from make_xyz.py
BASIS=cc-pvdz
FAIL="$BASE/failures.txt"; : > "$FAIL"

# qp run leaves ZMQ sockets in TIME_WAIT; firing ~4 runs per fast geometry can
# exhaust the PID-derived port range and make a bind fail transiently. Retry the
# step (a fresh process gets a fresh port); only retry on a bind error.
run_qp() {   # run_qp <outfile> <program>
  local out="$1" prog="$2" k
  for k in 1 2 3 4; do
    if timeout 900 qp run "$prog" > "$out" 2>&1; then return 0; fi
    grep -qiE "Unable to bind|bind the (PUB|REP|PULL|SUB) socket" "$out" || return 1
    echo "  $prog: ZMQ port busy (attempt $k), retry in 15s"
    sleep 15
  done
  return 1
}

while read -r rtag R xyz; do
  case "$rtag" in \#*|"") continue ;; esac
  gdir="$BASE/$rtag"; mkdir -p "$gdir"
  ez="$gdir/mol.ezfio"; rm -rf "$ez"
  qp create_ezfio -b "$BASIS" "$xyz" -o "$ez"
  qp set_file "$ez"
  run_qp "$gdir/scf.out"        scf        || { echo "$rtag scf"  >> "$FAIL"; continue; }
  run_qp "$gdir/fci.out"        fci        || { echo "$rtag fci"  >> "$FAIL"; continue; }
  run_qp "$gdir/print_1rdm.out" print_1rdm || { echo "$rtag 1rdm" >> "$FAIL"; continue; }
  run_qp "$gdir/print_2rdm.out" print_2rdm || { echo "$rtag 2rdm" >> "$FAIL"; continue; }
  sleep 1                                    # let ports drain between geometries
done < "$BASE/manifest.txt"

echo "scan done; failures (if any):"; cat "$FAIL" 2>/dev/null

# aggregate to NO basis + plot (numpy/matplotlib from your venv)
python /scratch/al3x/qp2/qp_bridge/qp_rdm.py            "$BASE"
python /scratch/al3x/qp2/qp_bridge/plot_qp_elements.py  "$BASE"
