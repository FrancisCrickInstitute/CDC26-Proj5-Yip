#!/usr/bin/env python
"""METAL_TABLE consistency: every row must be internally coherent and match reference data.

Why this exists: the table is hand-curated reference chemistry, and a wrong row is a wrong
prior handed to the network for every site of that element. An audit found copper encoded
with preferred coordination number 5 AND square-planar geometry -- square planar is
four-coordinate by definition, so the two fields cannot both be right.

What is asserted, for every row:
  1. the geometry string is one of GEOMETRIES;
  2. geometry and preferred coordination number agree -- tetrahedral -> 4,
     square_planar -> 4, octahedral -> 6, linear -> 2; "other" -> any CN (that is what
     "other" is for);
  3. group and period match the element's place in the periodic table. These are not
     typed in here: they are derived arithmetically from the atomic number (RDKit's
     periodic table), so the check is independent of whoever filled the table in;
  4. d-electron count -- for TRANSITION elements d == group - oxidation_state with
     0 <= d <= 10; for s- and p-block rows d == 0, the valence-d convention (Sn(II) and
     Pb(II) do have a filled 4d/5d shell, but it is core, not valence);
  5. ionic radius equals the Shannon effective CN-6 radius for that ion to within
     0.02 A, where a reference value is carried below. Rows with no reference value are
     PRINTED as unverified rather than silently passed;
  6. every element of TRANSITION has a row, and every geometry has a feature slot;
  7. the encoder round-trips the table: pref_coord_num_norm * 8 and ionic_radius_norm * 2
     recover the tabulated coordination number and radius.

Run:  $PYTHON tests/test_metal_table_consistency.py
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from pipeline.metal_features import (METAL_TABLE, TRANSITION, GEOMETRIES, FIELDS,
                                     atom_metal_features)

# Geometry -> the coordination number that geometry means. None = unconstrained.
GEOM_CN = {"tetrahedral": 4, "square_planar": 4, "octahedral": 6, "linear": 2,
           "other": None}

# R. D. Shannon, Acta Cryst. A32, 751-767 (1976): effective ionic radii, CN 6,
# high-spin where the spin states differ, for the oxidation state each row carries.
SHANNON_CN6 = {
    "LI": 0.76, "NA": 1.02, "K": 1.38, "MG": 0.72, "CA": 1.00, "SR": 1.18, "BA": 1.35,
    "V": 0.58, "CR": 0.615, "MN": 0.83, "FE": 0.78, "CO": 0.745, "NI": 0.69,
    "CU": 0.73, "ZN": 0.74, "MO": 0.59, "W": 0.60, "RH": 0.665, "PD": 0.86,
    "AG": 1.15, "CD": 0.95, "PT": 0.80, "AU": 1.37, "HG": 1.02, "PB": 1.19,
    # Shannon tabulates no CN-6 Sn(II) (only CN 8 = 1.22). 1.02 A is from "On the
    # effective ionic radii for the tin(II) cation", ADS 2022JPCS..17110992S, read off the
    # search summary rather than the full text; another source gave 0.96 A, so this one
    # reference value is provisional to about +/-0.06 A (see metal_features.py).
    "SN": 1.02,
}
NO_REFERENCE = {
    "RU": "Shannon tabulates no Ru(II) radius; the table carries 0.68 A, which is the "
          "Shannon Ru(III) CN-6 value, used as a proxy",
}
RADIUS_TOL = 0.02

_PERIOD_END_Z = [2, 10, 18, 36, 54, 86, 118]


def period_of(z):
    for i, end in enumerate(_PERIOD_END_Z):
        if z <= end:
            return i + 1
    raise ValueError("atomic number %d out of range" % z)


def group_of(z):
    """Group from atomic number, for s/p/d-block elements (no f-block)."""
    if z in (3, 11, 19, 37, 55, 87):
        return 1
    if z in (4, 12, 20, 38, 56, 88):
        return 2
    for d_start, offset in ((21, 18), (39, 36), (72, 68), (104, 100)):
        if d_start <= z <= d_start + 9:
            return z - offset
    for p_start, p_end, offset in ((5, 10, 2), (13, 18, 10), (31, 36, 18),
                                   (49, 54, 36), (81, 86, 68), (113, 118, 100)):
        if p_start <= z <= p_end:
            return z - offset
    raise ValueError("group not derivable for atomic number %d (f-block?)" % z)


def main():
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    pt = Chem.GetPeriodicTable()
    fails, unverified = [], []

    print("METAL_TABLE: %d rows, %d of them in TRANSITION\n" % (len(METAL_TABLE),
          len(TRANSITION)))
    hdr = "%-3s %2s %5s %5s %3s %4s %6s %4s %-13s" % (
        "el", "Z", "group", "perd", "ox", "d", "r_ion", "CN", "geometry")
    print(hdr); print("-" * len(hdr))

    for el, row in sorted(METAL_TABLE.items()):
        group, period, ox, dele, radius, cn, geom, hard = row
        z = pt.GetAtomicNumber(el.capitalize())
        print("%-3s %2d %5d %5d %3d %4d %6.3f %4d %-13s" %
              (el, z, group, period, ox, dele, radius, cn, geom))

        # 1 + 2: geometry vocabulary, and geometry vs coordination number
        if geom not in GEOMETRIES:
            fails.append("%s: geometry %r is not in GEOMETRIES" % (el, geom))
        elif GEOM_CN[geom] is not None and cn != GEOM_CN[geom]:
            fails.append("%s: geometry %r means CN %d, table says CN %d"
                         % (el, geom, GEOM_CN[geom], cn))
        if not 2 <= cn <= 12:
            fails.append("%s: preferred CN %d is outside 2-12" % (el, cn))

        # 3: group and period, derived from Z rather than trusted
        if group != group_of(z):
            fails.append("%s (Z=%d): group %d, periodic table says %d"
                         % (el, z, group, group_of(z)))
        if period != period_of(z):
            fails.append("%s (Z=%d): period %d, periodic table says %d"
                         % (el, z, period, period_of(z)))

        # 4: d-electron count
        if el in TRANSITION:
            expect = group - ox
            if dele != expect:
                fails.append("%s: d-electrons %d, but group %d minus oxidation state %d "
                             "is %d" % (el, dele, group, ox, expect))
            if not 0 <= dele <= 10:
                fails.append("%s: d-electron count %d is impossible" % (el, dele))
        elif dele != 0:
            fails.append("%s: non-transition row carries %d d-electrons (valence-d "
                         "convention requires 0)" % (el, dele))

        # 5: ionic radius against Shannon CN 6
        if el in SHANNON_CN6:
            ref = SHANNON_CN6[el]
            if abs(radius - ref) > RADIUS_TOL:
                fails.append("%s: ionic radius %.3f A differs from Shannon CN-6 %.3f A "
                             "by %.3f A (tolerance %.2f)"
                             % (el, radius, ref, abs(radius - ref), RADIUS_TOL))
        elif el in NO_REFERENCE:
            unverified.append("%s: %s" % (el, NO_REFERENCE[el]))
        else:
            fails.append("%s: no Shannon reference value and no documented reason" % el)

        # 7: the encoder must reproduce the row it was given
        v = atom_metal_features(el)
        got_cn = v[FIELDS.index("pref_coord_num_norm")] * 8.0
        got_r = v[FIELDS.index("ionic_radius_norm")] * 2.0
        if abs(got_cn - cn) > 1e-4 or abs(got_r - radius) > 1e-4:
            fails.append("%s: encoder round-trip gave CN %.4f, radius %.4f"
                         % (el, got_cn, got_r))
        if v[FIELDS.index("geom_" + geom)] != 1.0:
            fails.append("%s: geometry one-hot slot geom_%s not set" % (el, geom))

    # 6: coverage
    missing = sorted(TRANSITION - set(METAL_TABLE))
    if missing:
        fails.append("in TRANSITION but absent from METAL_TABLE: %s" % ", ".join(missing))
    for g in GEOMETRIES:
        if "geom_" + g not in FIELDS:
            fails.append("geometry %r has no feature slot" % g)

    print("\nionic radii checked against Shannon CN-6: %d of %d rows"
          % (len(SHANNON_CN6), len(METAL_TABLE)))
    if unverified:
        print("not verified against a reference (reported, not passed):")
        for u in unverified:
            print("  -", u)

    print()
    if fails:
        print("FAILURES (%d):" % len(fails))
        for f in fails:
            print("  -", f)
        return 1
    print("METAL TABLE CONSISTENCY TESTS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
