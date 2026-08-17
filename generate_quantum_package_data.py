"""Generate SyNOF-compatible reference RDM data with Quantum Package."""

import argparse

from synof.quantum_package import run_quantum_package_scan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--molecule", default=None,
        help="geometry mode; default: MOLECULE from config.py",
    )
    parser.add_argument(
        "--basis", default=None,
        help="basis set; default: BASIS from config.py",
    )
    parser.add_argument("--points", type=int, default=None)
    parser.add_argument("--r-min", type=float, default=None)
    parser.add_argument("--r-max", type=float, default=None)
    parser.add_argument(
        "--qp-root", default=None,
        help="Quantum Package root; default: QP_ROOT/QUANTUM_PACKAGE_ROOT",
    )
    parser.add_argument("--n-det-max", type=int, default=None)
    parser.add_argument(
        "--pt2-max", type=float, default=None,
        help="CIPSI PT2 stopping threshold in Hartree",
    )
    parser.add_argument("--charge", type=int, default=None)
    parser.add_argument("--multiplicity", type=int, default=None)
    parser.add_argument(
        "--qp-nic", default=None,
        help="Quantum Package network interface (for example lo or lo0)",
    )
    parser.add_argument(
        "--prepare-only", action="store_true",
        help="write XYZ/job scripts and manifest without executing QP",
    )
    storage = parser.add_mutually_exclusive_group()
    storage.add_argument(
        "--retain-raw-workfiles", dest="retain_raw_workfiles",
        action="store_true",
        help="keep mol.ezfio/ and mol.h5/ after canonical validation",
    )
    storage.add_argument(
        "--compact", dest="retain_raw_workfiles", action="store_false",
        help="remove mol.ezfio/ and mol.h5/ after canonical validation",
    )
    parser.set_defaults(retain_raw_workfiles=None)
    args = parser.parse_args()
    run_quantum_package_scan(
        molecule=args.molecule,
        basis=args.basis,
        points=args.points,
        r_min=args.r_min,
        r_max=args.r_max,
        qp_root=args.qp_root,
        n_det_max=args.n_det_max,
        pt2_max=args.pt2_max,
        charge=args.charge,
        multiplicity=args.multiplicity,
        qp_nic=args.qp_nic,
        execute=not args.prepare_only,
        retain_raw_workfiles=args.retain_raw_workfiles,
    )


if __name__ == "__main__":
    main()
