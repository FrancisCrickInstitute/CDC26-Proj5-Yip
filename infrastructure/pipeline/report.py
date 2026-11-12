#!/usr/bin/env python
"""Build a shareable, self-contained HTML report on the AtomFlow metal training setup.

Everything is inlined -- no CDN, no external CSS, no fonts -- so the file works offline and
survives being emailed. The loss curve, if a training log exists, is rendered to an embedded
base64 PNG rather than a JS chart library for the same reason.
"""
import base64, io, json, os, html


def _fig_to_b64(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=144, bbox_inches="tight")
    return base64.b64encode(buf.getvalue()).decode()


def loss_figure(rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    steps = [r["step"] for r in rows]
    ax = axes[0]
    for key, lab in (("total", "total"), ("mse", "endpoint MSE"),
                     ("lig_total", "ligand fidelity")):
        ys = [r.get(key) for r in rows]
        if any(y is not None for y in ys):
            ax.plot(steps, ys, lw=1.4, label=lab)
    ax.set_xlabel("step"); ax.set_ylabel("loss"); ax.set_yscale("log")
    ax.legend(frameon=False, fontsize=8); ax.set_title("Training loss", fontsize=10)
    ax = axes[1]
    for key, lab in (("lig_bond_length", "bond length"),
                     ("lig_distance_matrix", "distance matrix"),
                     ("lig_planarity", "ring planarity")):
        ys = [r.get(key) for r in rows]
        if any(y is not None for y in ys):
            ax.plot(steps, ys, lw=1.4, label=lab)
    ax.set_xlabel("step"); ax.set_ylabel("loss"); ax.set_yscale("log")
    ax.legend(frameon=False, fontsize=8)
    ax.set_title("Ligand fidelity terms", fontsize=10)
    for a in axes:
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return _fig_to_b64(fig)


CSS = """
:root{--ink:#16202b;--mut:#5c6b7a;--line:#dfe5ec;--bg:#fbfcfd;--warn:#8a4b00;
      --warnbg:#fff6e8;--bad:#8f1d1d;--badbg:#fdeeee;--ok:#13543a;--okbg:#eaf6f0;}
*{box-sizing:border-box}
body{margin:0;padding:0 0 64px;background:var(--bg);color:var(--ink);
     font:15px/1.6 -apple-system,BlinkMacSystemFont,"Segoe UI",Helvetica,Arial,sans-serif;}
header{background:#16202b;color:#fff;padding:30px 28px 24px}
header h1{margin:0 0 6px;font-size:23px;letter-spacing:-.2px}
header .sub{color:#9fb0c0;font-size:13px}
main{max-width:1060px;margin:0 auto;padding:0 20px}
section{background:#fff;border:1px solid var(--line);border-radius:8px;
        margin:20px 0;padding:20px 22px}
h2{font-size:17px;margin:0 0 4px;letter-spacing:-.2px}
h2 .n{color:var(--mut);font-weight:400;margin-right:8px}
h3{font-size:14px;margin:20px 0 6px;color:var(--ink)}
p{margin:8px 0}
.lede{color:var(--mut);font-size:13.5px;margin:0 0 14px}
table{border-collapse:collapse;width:100%;font-size:13px;margin:10px 0}
th,td{border-bottom:1px solid var(--line);padding:7px 9px;text-align:left;vertical-align:top}
th{background:#f3f6f9;font-weight:600;font-size:12px;text-transform:uppercase;
   letter-spacing:.03em;color:var(--mut)}
td.num,th.num{text-align:right;font-variant-numeric:tabular-nums}
code,.mono{font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;font-size:12.5px}
code{background:#f1f4f8;padding:1px 5px;border-radius:3px}
.note{border-left:3px solid var(--line);padding:9px 13px;margin:12px 0;
      background:#f7f9fb;font-size:13.5px;border-radius:0 5px 5px 0}
.warn{border-left-color:#d79a3c;background:var(--warnbg)}
.bad{border-left-color:#c14b4b;background:var(--badbg)}
.ok{border-left-color:#3d9070;background:var(--okbg)}
.tag{display:inline-block;font-size:11px;padding:2px 8px;border-radius:11px;
     font-weight:600;letter-spacing:.02em}
.t-ok{background:var(--okbg);color:var(--ok)}
.t-warn{background:var(--warnbg);color:var(--warn)}
.t-bad{background:var(--badbg);color:var(--bad)}
.t-pend{background:#eef1f5;color:var(--mut)}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:10px;margin:12px 0}
.stat{border:1px solid var(--line);border-radius:6px;padding:10px 12px;background:#fcfdfe}
.stat .v{font-size:19px;font-weight:650;font-variant-numeric:tabular-nums}
.stat .k{font-size:11.5px;color:var(--mut);text-transform:uppercase;letter-spacing:.03em}
.crit{border:1px solid var(--line);border-radius:7px;margin:11px 0;overflow:hidden}
.crit .hd{padding:9px 13px;background:#f3f6f9;font-weight:600;font-size:13.5px;
          display:flex;justify-content:space-between;gap:10px;align-items:center}
.crit .bd{padding:11px 13px;font-size:13.5px}
.crit .bd .fix{margin-top:7px;color:var(--mut);font-size:13px}
img.chart{width:100%;border:1px solid var(--line);border-radius:6px;background:#fff}
footer{max-width:1060px;margin:26px auto 0;padding:0 20px;color:var(--mut);font-size:12px}
ul{margin:7px 0 7px 20px;padding:0}
li{margin:4px 0}
"""

_HERE = os.path.dirname(os.path.abspath(__file__))


def _load(name, default=None):
    p = os.path.join(_HERE, "handoff", name)
    return json.load(open(p)) if os.path.exists(p) else default


FACTS = _load("facts.json")
LEARN = _load("learning_summary.json")
LEARN2 = _load("learning_summary_rebal.json")
IMB = _load("imbalance.json")


def build(out_path="model_training_report.html", log_path=None, manifest_path=None):
    rows, manifest = [], None
    if log_path and os.path.exists(log_path):
        # Parse by brace balance rather than by line: a JSONL file copied through an SSH
        # transport can arrive with long records folded across lines, and a naive
        # line-per-record read then dies on the first wrapped row.
        raw, objs, buf = open(log_path, newline="").read().replace("\r", ""), [], ""
        for ch in raw:
            buf += ch
            if buf.count("{") and buf.count("{") == buf.count("}"):
                try:
                    objs.append(json.loads(buf.strip())); buf = ""
                except Exception:
                    pass
        rows = sorted(objs, key=lambda r: r.get("step", 0))
    if manifest_path and os.path.exists(manifest_path):
        manifest = json.load(open(manifest_path))
    man = manifest or {}
    P = []; A = P.append
    A("<!doctype html><meta charset='utf-8'>"
      "<title>AtomFlow metal training - setup and critique</title>"
      f"<style>{CSS}</style>")
    A("<header><h1>Extending AtomFlow to metal-containing ligands</h1>"
      "<div class='sub'>Training setup &mdash; input data, curation, architecture, "
      "cross-validation &mdash; and a critique of all four. CDC26 Project 5.</div></header><main>")

    # 0 -------------------------------------------------------------- scope
    A("<section><h2><span class='n'>0</span>What this document is, and is not</h2>")
    A("<p>" + ("<span class='tag t-ok'>smoke run completed</span>" if rows else
               "<span class='tag t-pend'>no training results yet</span>") + "</p>")
    A("<p class='lede'>This describes the training setup that has been built and why. "
      "It is not a results report.</p>")
    if not rows:
        A("<div class='note bad'><b>No learning curve exists yet.</b> The first overfit smoke "
          "test had not returned when this was written. Nothing here is evidence that the model "
          "learns metal geometry &mdash; that question is open, and section 7 is deliberately "
          "empty rather than filled with a projection.</div>")
    A("<div class='note'><b>Provenance.</b> The data package, its tiers and its splits were built "
      "by a teammate. Sections 1&ndash;3 quote <code>data/processed/README.md</code> and "
      "<code>splits_summary.txt</code> rather than inferring from the directory layout. Sections "
      "4&ndash;6 are this work and are checkable against the repository. Anything not yet run "
      "says so.</div></section>")

    # 1 -------------------------------------------------------------- data
    A("<section><h2><span class='n'>1</span>Input data</h2>"
      "<p class='lede'>Two stages: reproduce AtomFlow on general protein&ndash;ligand data, then "
      "fine-tune on metal-containing ligands and test on organometallics.</p><table>"
      "<tr><th>Source</th><th class='num'>Items</th><th>What it is</th><th>Role</th></tr>")
    for name, n, what, role in FACTS["datasets"]:
        A(f"<tr><td><b>{html.escape(name)}</b></td><td class='num mono'>{n}</td>"
          f"<td>{html.escape(what)}</td><td>{html.escape(role)}</td></tr>")
    A("</table><h3>Metal sites are stratified into four tiers by coordination chemistry</h3>"
      "<p>The tier is not a difficulty label. It states what the metal is bonded to, which "
      "determines whether a bond graph can describe the site at all.</p><table>"
      "<tr><th>Tier</th><th>Metal environment</th><th>Role</th><th class='num'>All</th>"
      "<th class='num'>Usable train</th><th class='num'>Usable val</th>"
      "<th class='num'>Usable test</th></tr>")
    for t, desc, role, all_n, tr, va, te in FACTS["tiers"]:
        hl = " style='background:#fff6e8'" if t == "A" else ""
        A(f"<tr{hl}><td><b>{t}</b></td><td>{html.escape(desc)}</td><td>{html.escape(role)}</td>"
          f"<td class='num mono'>{all_n:,}</td><td class='num mono'>{tr:,}</td>"
          f"<td class='num mono'>{va:,}</td><td class='num mono'>{te:,}</td></tr>")
    A("</table>"
      "<div class='note warn'><b>Tier A has zero training sites, by design.</b> Organometallics "
      "&mdash; metal bonded directly to carbon &mdash; are held out entirely as the generalisation "
      "test. Within it, <code>transition_metal_organometallic</code> (183 sites) is the class of "
      "interest; <code>organo_main_group_Hg_Sn_Pb</code> (54) is easy and over-represented, and "
      "<code>cobalamin</code> (15) is close to one molecule repeated. A single tier-A number would "
      "flatter the result.</div>"
      "<p>&ldquo;Usable&rdquo; applies the clean filter <code>fits_512 &amp; lig_complete &amp; "
      "resolution &le; 3.0</code>. Counts derive from BioLiP2, which keeps only biologically "
      "relevant ligands, so they are a <i>lower bound</i> on what the PDB contains.</p></section>")

    # 2 ---------------------------------------------------------- curation
    A("<section><h2><span class='n'>2</span>Cleaning and curation</h2>"
      "<p class='lede'>What was removed, what was reconstructed, and what was deliberately left "
      "alone.</p>")
    A("<h3>Protein side</h3><ul>"
      "<li>Stored as gzipped mmCIF, protein residues only, author chain identifiers and numbering "
      "preserved.</li>"
      "<li>Hydrogens and alternate locations removed; the <b>first altloc is kept</b> rather than "
      "the highest-occupancy one.</li>"
      "<li>For fine-tune sites, every chain with an atom within 6 &Aring; of the ligand is "
      "retained; <code>primary_chain</code> is the chain with the most contacts.</li>"
      "<li>SCOPe domains were cut from current PDB entries rather than SCOPe's own pdbstyle files, "
      "so 275 domains from since-obsoleted entries were dropped.</li></ul>")
    A("<h3>Ligand side</h3><ul>"
      "<li>Atoms and bond orders come from the wwPDB Chemical Component Dictionary; 3D coordinates "
      "come from the PDB entry itself for fine-tune sites, or CCD ideal geometry for the library "
      "(<code>coord_source</code> records which).</li>"
      "<li><b>Metal&ndash;ligand bonds are written as plain single bonds</b> exactly as the CCD "
      "lists them: no dative bonds, no bond charges.</li>"
      "<li>Hydrogens are mostly absent. Files must be read with "
      "<code>sanitize=False</code> &mdash; RDKit's valence model rejects most metal complexes "
      "outright.</li></ul>")
    A("<h3>Records that were dropped, and why</h3><table>"
      "<tr><th class='num'>Count</th><th>Reason</th></tr>"
      "<tr><td class='num mono'>148</td><td>ligand residue not found in the mmCIF</td></tr>"
      "<tr><td class='num mono'>11</td><td>file read errors</td></tr>"
      "<tr><td class='num mono'>12</td><td>ligand has no modelled metal atom (excluded on purpose)</td></tr>"
      "<tr><td class='num mono'>275</td><td>SCOPe domains from obsoleted PDB entries</td></tr></table>"
      "<p>Each retains a <code>status</code> in <code>finetune/sites_raw.csv</code> or "
      "<code>pretrain/scope_manifest.csv</code>, so exclusions are auditable rather than silent "
      "&mdash; which is the right call and not the norm.</p>")
    A("<div class='note warn'><b>Incompleteness that survives curation.</b> About 40% of tier A "
      "ligands are only partially modelled (<code>lig_complete = False</code>), typically missing "
      "one atom. The 512-token cap &mdash; tokens being residues plus ligand heavy atoms &mdash; "
      "keeps 77% of PDBbind (14,617 of 19,037) but only 57% of tier C and 29% of tier D, because "
      "metalloprotein assemblies are large. Cropping instead of dropping is an open decision.</div>")
    A("<div class='note bad'><b>A defect found in our own derived files.</b> The CCD-derived "
      "<code>HEM.sdf</code> carries 2 of 32 X&ndash;H bonds at implausible lengths "
      "(12.433 &Aring; and 4.700 &Aring;) against a median of 0.970 &Aring;. Hydrogens are never "
      "tokenised so training is unaffected, but it shows the conversion is not clean, and the "
      "loader now reports it rather than passing it through. It was found only because a test "
      "measured the input instead of trusting it.</div></section>")

    # 3 ------------------------------------------------------------ splits
    A("<section><h2><span class='n'>3</span>Cross-validation strategy</h2>"
      "<p class='lede'>Sequence-clustered, leakage-controlled, and &mdash; importantly &mdash; a "
      "single split rather than k-fold.</p>")
    A("<h3>How the split was made</h3><ul>"
      "<li>All items from all three datasets &mdash; PDBbind, SCOPe and the fine-tune sites "
      "&mdash; were clustered <b>together</b> with MMseqs2 at 30% sequence identity and 80% "
      "target coverage, on the primary receptor sequence.</li>"
      "<li>Whole clusters are assigned to one split, never divided. Cluster-level 90 / 5 / 5 for "
      "train / val / test.</li>"
      "<li>Tier A is split 80% test, 20% val, with no training share.</li>"
      "<li>Seed 2026 throughout; the build is deterministic and re-runnable via the "
      "<code>scripts/10_*</code> &hellip; <code>90_verify.py</code> chain.</li></ul>")
    A("<h3>The leakage control that matters most</h3>"
      "<p>A fourth split value, <code>excluded_similar_to_A</code>, captures <i>any item in any "
      "dataset that shares a cluster with a tier A site</i>. It removes <b>3,016 PDBbind "
      "complexes (16%)</b> and <b>161 SCOPe domains</b> from training.</p>"
      "<p>This is not a cosmetic filter. Carbonic anhydrase, the kinases, HIV protease and "
      "streptavidin all have organometallic ligands somewhere in the PDB, so without this "
      "exclusion the stage-1 model would have been pre-trained on close homologs of the stage-2 "
      "test proteins, and the headline generalisation claim would be void. A parallel column "
      "<code>split_no_exclusion</code> keeps those items in training, for faithfully reproducing "
      "the paper before switching to the stricter column for evaluation.</p>")
    A("<div class='note'><b>Redundancy is handled by weighting, not deduplication.</b> The "
      "fine-tune set is heavily repetitive &mdash; on the order of 100 myoglobin&ndash;haem "
      "entries &mdash; so each item carries <code>sample_weight = 1 / cluster_size</code>. "
      "Unweighted training would optimise mostly for globins.</div>")
    A("<div class='note warn'><b>What this strategy is not.</b> It is one split under one seed, "
      "not k-fold and not repeated. There is therefore no variance estimate on any metric derived "
      "from it: a difference between two model variants cannot be distinguished from split noise. "
      "With a tier A test set of 111 usable sites spanning only tens of independent clusters, that "
      "limitation is material, not theoretical.</div></section>")

    # 4 ------------------------------------------------------ architecture
    A("<section><h2><span class='n'>4</span>Model architecture</h2>"
      "<p class='lede'>A conditional 3D generative model, not a sequence model. Input is a ligand "
      "chemical graph plus a target residue count; output is a protein backbone with a "
      "co-generated ligand conformer.</p><table>"
      "<tr><th>Component</th><th>Setting</th></tr>")
    for k, v in FACTS["arch"]:
        A(f"<tr><td><b>{html.escape(k)}</b></td><td>{html.escape(v)}</td></tr>")
    A("</table>")
    A("<div class='note bad'><b>The defect this project exists to fix.</b> Because "
      "<code>enable_sequence</code> is False, the 140-dimensional token-type one-hot is dropped "
      "from the sequence features. The remaining 147 columns contain nothing that distinguishes "
      "one element from another, so the feature vectors for Zn<sup>2+</sup>, Mg<sup>2+</sup> and "
      "Ca<sup>2+</sup> were <b>bit-identical</b>. No training schedule could have fixed that: the "
      "distinction was absent from the input.</div>")
    A("<div class='note ok'><b>What was added.</b> An 18-dimensional metal descriptor block "
      "appended at the end of the sequence features, widening them 147 &rarr; 165. Compact "
      "physical descriptors &mdash; group, period, d-electron count, ionic radius, preferred "
      "coordination number, hardness, preferred geometry, formal charge &mdash; rather than a "
      "per-element one-hot, so the representation extends to metals absent from training. The "
      "seven common ions go from 5 distinct vectors to 7. Oxidation state is carried only when "
      "the input states it; the table's common value is a prior, not a measurement, and is never "
      "silently promoted to data.</div>")
    A("<p>The three matrices consuming those features were widened by appending <b>zero</b> "
      "columns (+9,216 parameters), so the modified model is arithmetically the released model "
      "until those columns are trained. Verified on GPU: designs for OQO, ZN and HEM are "
      "byte-identical to their pre-metal baselines. Zinc is the load-bearing case &mdash; its "
      "descriptor carries ten non-zero fields, so the block is demonstrably populated and flowing "
      "through the network rather than being skipped.</p>")
    A("<div class='note warn'><b>Deliberately not changed: the pair features.</b> Their width is "
      "computed as <code>len(bond_types)</code>, so adding any bond type &mdash; even one mapped to "
      "an existing slot &mdash; grows the pair dimension from 5 to 6 and invalidates the released "
      "<code>linear_pair_z</code> weights. Dative bonds are therefore handled at the lookup site, "
      "not by extending the table. The consequence is that protein&harr;metal coordination still "
      "cannot be expressed as a pair feature.</div></section>")

    # 4b ------------------------------------------ feature extraction audit
    AUD = _load("metal_audit.json", [])
    if AUD:
        A("<section><h2><span class='n'>4b</span>Are the metal characteristics actually being "
          "extracted?</h2>"
          "<p class='lede'>Audited over every metal atom in the 15 metal ligands. The answer "
          "splits three ways, and the three are not equally trustworthy.</p>")
        n = len(AUD)
        n_chg = sum(1 for r in AUD if r["sdf_formal_charge"])
        n_ox = sum(1 for r in AUD if r["ox_known"])
        n_bond = sum(1 for r in AUD if r["graph_degree"] > 0)
        n_mismatch = sum(1 for r in AUD if r["graph_degree"] > 0
                         and r["graph_degree"] != r["table_pref_cn"])
        A("<div class='grid'>")
        for v, k in ((f"{n}", "metal atoms audited"),
                     (f"{n_chg}/{n}", "carry a formal charge"),
                     (f"{n_ox}/{n}", "state an oxidation state"),
                     (f"{n_mismatch}/{n_bond}", "degree &ne; table CN")):
            A(f"<div class='stat'><div class='v'>{v}</div><div class='k'>{k}</div></div>")
        A("</div>")
        A("<h3>Measured from the file &mdash; genuinely extracted</h3><ul>"
          "<li><b>Element identity</b>: correct in all " + str(n) + " cases.</li>"
          "<li><b>Graph degree</b>: correct where connectivity exists &mdash; haem and haem-c "
          "iron both read degree 4 against 4 observed neighbours.</li>"
          f"<li><b>Formal charge</b>: present for only {n_chg} of {n}. The eight bare ions carry it "
          "correctly, and so does chlorophyll's magnesium (+2). But <b>10 of the 11 bonded metals "
          "read +0</b> &mdash; haem iron, haem-c iron, cobalamin cobalt, all four "
          "Fe<sub>4</sub>S<sub>4</sub> irons, both Fe<sub>2</sub>S<sub>2</sub> irons and the "
          "molybdenum &mdash; although haem iron is Fe(II)/Fe(III), not neutral. Chlorophyll is the "
          "one counter-example and shows the gap is a property of how each component was deposited "
          "in the CCD, not an inherent limit of the format. The charge was not invented where "
          "absent.</li>"
          "</ul>")
        A("<h3>Looked up from an element table &mdash; a prior, not a measurement</h3>"
          "<p>Group, period, d-electron count, ionic radius, hardness, preferred coordination "
          "number and preferred geometry are element constants. They are accurate <i>as element "
          "constants</i>, but they describe what the element typically does, not what it does "
          "at this site.</p><table>"
          "<tr><th>Ligand</th><th>Metal</th><th class='num'>Formal charge</th>"
          "<th class='num'>Graph degree</th><th class='num'>Table preferred CN</th>"
          "<th>Table geometry</th></tr>")
        for r in AUD:
            g = (r["table_geometry"] or ["-"])[0].replace("geom_", "")
            bad = " style='background:#fdeeee'" if (r["graph_degree"] > 0 and
                                                   r["graph_degree"] != r["table_pref_cn"]) else ""
            A(f"<tr{bad}><td class='mono'>{r['ligand']}</td><td>{r['element'].title()}</td>"
              f"<td class='num mono'>{r['sdf_formal_charge']:+d}</td>"
              f"<td class='num mono'>{r['graph_degree']}</td>"
              f"<td class='num mono'>{r['table_pref_cn']}</td><td>{g}</td></tr>")
        A("</table>")
        A("<div class='note bad'><b>The site-specific geometry is not captured.</b> Haem's iron "
          "is four-coordinate in the file while its feature vector says preferred CN 6, "
          f"octahedral. For {n_mismatch} of the {n_bond} bonded metals the graph degree disagrees "
          "with the table's preferred coordination number. The network is told &ldquo;iron likes "
          "octahedral six-coordination&rdquo; and nothing about the square-planar four-coordinate "
          "reality of this porphyrin. Observed coordination <i>is</i> computable from coordinates "
          "already in hand &mdash; it was computed to produce this table &mdash; but it is not "
          "fed to the model.</div>")
        A(f"<div class='note warn'><b>Two of the eighteen dimensions are dead.</b> "
          f"<code>oxidation_state_known</code> and <code>oxidation_state_norm</code> are zero on "
          f"all {n} atoms, because no source states an oxidation state. They cost parameters and "
          "carry no information on any real example.</div>")
        A("<div class='note bad'><b>A table error found by this audit.</b> Copper is encoded with "
          "preferred CN 5 and <code>square_planar</code> geometry. Those are inconsistent &mdash; "
          "square planar is four-coordinate. Cu(II) in proteins is typically 4&ndash;6 with "
          "Jahn&ndash;Teller distortion, so the honest encoding is CN 4 with square planar, or "
          "CN 6 with <code>other</code>.</div>")
        A("<div class='note ok'><b>What this does not undermine.</b> The descriptors still make "
          "the metals distinguishable, which is the defect that blocked everything: Zn, Mg and Ca "
          "were bit-identical before and are distinct now. The question here is whether they are "
          "described <i>richly</i> enough &mdash; at element level yes, at site level no.</div>")
        A("</section>")

    # 5 -------------------------------------------------------- objective
    A("<section><h2><span class='n'>5</span>Training objective</h2>"
      "<p class='lede'>The released code ships inference only. Every loss weight and the learning "
      "rate are 0.0, the data paths are the literal string <code>'xxx'</code>, and there is no "
      "<code>training_step</code>, <code>configure_optimizers</code> or <code>Trainer</code> "
      "anywhere in the package.</p>")
    A("<p>Further, <code>calculate_loss</code> returns only a violation term: the FAPE, "
      "distogram, MSE and smooth-LDDT terms have configuration weights but are never computed "
      "there. The partitioned primitives do exist as separate functions in "
      "<code>gm/flow/utils.py</code>, so building an objective is assembly rather than new "
      "mathematics &mdash; but it is assembly that had to be done.</p>")
    A("<h3>Terms currently enabled</h3><table>"
      "<tr><th>Term</th><th>What it constrains</th></tr>"
      "<tr><td><b>Endpoint regression</b></td><td>predicted biotoken positions against the true "
      "ones &mdash; the flow-matching objective in its endpoint form</td></tr>"
      "<tr><td><b>Ligand distance matrix</b></td><td>all pairwise heavy-atom distances against the "
      "input ligand's, Huber-weighted so one stray atom cannot dominate the gradient</td></tr>"
      "<tr><td><b>Ligand bond lengths</b></td><td>the bonded skeleton including dative "
      "metal&ndash;donor bonds, weighted separately because a 0.6 &Aring; bond is chemically "
      "impossible rather than merely inaccurate</td></tr>"
      "<tr><td><b>Ring planarity</b></td><td>per-ring out-of-plane RMS against the "
      "<i>input's own</i> value, not against zero &mdash; real cofactors are not flat</td></tr>"
      "</table>")
    A("<p>The three ligand terms make the input-versus-output comparison an objective rather than "
      "only a report, and each mirrors a check in the test module so a training curve reads "
      "against the same numbers the report prints. All three are invariant to rigid motion by "
      "construction: they constrain internal geometry, while where the ligand sits in the pocket "
      "remains the job of the inter-entity terms. Verified on haem &mdash; exactly 0.0 for a "
      "perfect copy, 5.1&times;10<sup>-8</sup> after a random rotation and a 44 &Aring; "
      "translation, monotone in distortion, finite gradients.</p>")
    A("<div class='note bad'><b>A silent-failure trap in the released code.</b> "
      "<code>cfg.diffuse_mol</code> is dead &mdash; it appears only in the configuration literal "
      "and no code reads it. The two paths then disagree: the sampler diffuses every token "
      "including the ligand, while <code>data_postprocess</code> marks ligand tokens <i>fixed</i>. "
      "Since the loss substitutes ground truth wherever the fixed mask is 1, a training batch "
      "built the obvious way gives the ligand <b>exactly zero gradient</b> &mdash; silently, with "
      "a total loss that still falls because the protein keeps learning. The trainer overrides "
      "this to match the sampler.</div>")
    A("<div class='note warn'><b>A second trap, specific to bare metal ions.</b> The routine that "
      "builds a local frame per ligand atom needs three graph neighbours; a bare ion has fewer "
      "than two, and the frame construction places its epsilon inside a square root, so a "
      "collapsed frame yields a rank-deficient zero rotation rather than an error. It is reached "
      "only from the loss, never from sampling &mdash; so it affects training exclusively. A guard "
      "drops degenerate triplets, and the trainer refuses to start if that guard is absent.</div>")
    A("<div class='note warn'><b>Not the paper's objective.</b> The paper replaces the "
      "flow-matching loss with a FAPE reformulation and adds a distogram auxiliary. Neither is "
      "enabled in the current runs. Any result produced now is <i>not</i> a reproduction of the "
      "paper and must not be described as one.</div></section>")

    # 6 ---------------------------------------------------------- results
    A("<section><h2><span class='n'>6</span>Training run</h2>")
    if rows and LEARN:
        A("<p class='lede'>Overfit smoke test: two metal complexes, revisited for 120 steps. The "
          "only question it answers is whether the loop learns at all &mdash; and it returned a "
          "clear negative about the ligand, which is exactly what such a test is for.</p>")
        A("<div class='grid'>")
        for v, k in ((f"{man['n_items']}", "complexes"),
                     (f"{len(rows)}", "steps logged"),
                     (f"{man['n_parameters']:,}", "parameters"),
                     (f"{IMB['lig_pct']:.2f}%", "ligand share of loss"),
                     (f"{IMB['grad_median']:.0f}", "median grad norm")):
            A(f"<div class='stat'><div class='v'>{v}</div><div class='k'>{k}</div></div>")
        A("</div>")
        try:
            A(f"<img class='chart' alt='training loss curves' "
              f"src='data:image/png;base64,{loss_figure(rows)}'>")
        except Exception as e:
            A(f"<div class='note bad'>Figure failed: {html.escape(type(e).__name__)}</div>")
        A("<h3>Did it learn? Protein yes, ligand no.</h3>"
          "<p>The endpoint MSE scales strongly with the sampled timestep, so a raw first-versus-last "
          "comparison is meaningless. Each number below is a half-to-half change with the timestep "
          "regressed out (quadratic in <i>t</i>), computed per complex.</p><table>"
          "<tr><th>Term</th><th>Complex</th><th class='num'>First half</th>"
          "<th class='num'>Second half</th><th class='num'>Change</th><th>Direction</th></tr>")
        labels = {"mse": "protein endpoint MSE", "lig_total": "ligand fidelity, total",
                  "lig_bond_length": "ligand bond length",
                  "lig_planarity": "ligand ring planarity",
                  "lig_distance_matrix": "ligand distance matrix"}
        for key in ("mse", "lig_total", "lig_bond_length", "lig_planarity",
                    "lig_distance_matrix"):
            for item in sorted({r["item"] for r in rows}):
                a, b, _sl = LEARN[f"{item}|{key}"]
                pct = 100 * (b - a) / a
                good = pct < 0
                tag = ("<span class='tag t-ok'>improved</span>" if good
                       else "<span class='tag t-bad'>worsened</span>")
                A(f"<tr><td>{labels[key]}</td><td class='mono'>{item}</td>"
                  f"<td class='num mono'>{a:.4f}</td><td class='num mono'>{b:.4f}</td>"
                  f"<td class='num mono'>{pct:+.1f}%</td><td>{tag}</td></tr>")
        A("</table>")
        A(f"<div class='note bad'><b>The loss weighting was wrong by roughly two orders of "
          f"magnitude.</b> Median endpoint MSE was {IMB['mse_median']:.0f} against a median ligand "
          f"fidelity of {IMB['lig_median']:.2f}, so at equal weights the fidelity terms "
          f"contributed <b>{IMB['lig_pct']:.2f}%</b> of the total loss. The optimiser traded "
          "ligand geometry away to improve protein placement &mdash; entirely rational given that "
          "objective, and precisely the behaviour the fidelity terms were added to prevent. "
          f"Parity would need a ligand weight near {IMB['ratio_median']:.0f}.</div>")
        A(f"<div class='note warn'><b>Gradients were also unclipped.</b> Median norm "
          f"{IMB['grad_median']:.0f}, maximum {IMB['grad_max']:.0f}, against a nominal clip of "
          "1e9. A rebalanced run follows with a ligand weight of 100 and clipping at 1.0.</div>")
        A("<div class='note'><b>What the featurisation got right.</b> Both complexes tokenised "
          "cleanly (145 and 314 tokens; 21 and 54 ligand heavy atoms), and the bond lengths "
          "measured from the token coordinates match the source SDF conformer to 0.000 &Aring;, "
          "confirming the fidelity reference is aligned to what the model actually sees.</div>")
        if LEARN2:
            A("<h3>Run 2: reweighted, and now both objectives improve</h3>"
              "<p>Same two complexes, 200 steps, ligand weight raised from 1 to 100 and gradient "
              "clipping set to 1.0. The fidelity terms now carry about 12% of the objective "
              "instead of 0.35%.</p><table>"
              "<tr><th>Term</th><th>Complex</th><th class='num'>Run 1</th>"
              "<th class='num'>Run 2</th><th>Verdict</th></tr>")
            lab2 = {"mse": "protein endpoint MSE", "lig_bond_length": "ligand bond length",
                    "lig_planarity": "ligand ring planarity",
                    "lig_distance_matrix": "ligand distance matrix",
                    "lig_diag_bond_rmsd": "bond RMSD vs input (&Aring;)"}
            for key in ("mse", "lig_bond_length", "lig_distance_matrix", "lig_planarity",
                        "lig_diag_bond_rmsd"):
                for item in sorted({r["item"] for r in rows}):
                    k = f"{item}|{key}"
                    if k not in LEARN2:
                        continue
                    a2, b2, _ = LEARN2[k]
                    p2 = 100 * (b2 - a2) / a2
                    if k in LEARN:
                        a1, b1, _ = LEARN[k]
                        p1 = f"{100 * (b1 - a1) / a1:+.1f}%"
                    else:
                        p1 = "&mdash;"
                    tag = ("<span class='tag t-ok'>improving</span>" if p2 < 0
                           else "<span class='tag t-bad'>worsening</span>")
                    A(f"<tr><td>{lab2[key]}</td><td class='mono'>{item}</td>"
                      f"<td class='num mono'>{p1}</td>"
                      f"<td class='num mono'>{p2:+.1f}%</td><td>{tag}</td></tr>")
            A("</table>")
            A("<div class='note ok'><b>The regression is fixed.</b> Protein MSE still falls "
              "(34&ndash;36%), and the ligand terms now fall with it instead of against it: bond "
              "length 21&ndash;29% better, distance matrix 19&ndash;34% better. In physical units "
              "the bond RMSD against the input conformer dropped from 0.359 to 0.310 &Aring; and "
              "from 0.214 to 0.176 &Aring;. Training is now moving towards reproducing the input "
              "ligand rather than away from it.</div>")
            A("<div class='note warn'><b>One term still misbehaves.</b> Ring planarity worsened "
              "23.7% on 1esz, which has a single ring, while improving 22.2% on 6rsa. With one "
              "ring the term is a single scalar and may simply be noise, but it should be watched "
              "on a cofactor with a large conjugated core such as haem.</div>")
        A("<div class='note warn'><b>Read this narrowly.</b> It shows gradients flow and the "
          "optimiser reduces a protein objective on two complexes it sees repeatedly. It says "
          "nothing about generalisation, nothing about held-out metal sites, and nothing about "
          "the paper's benchmark.</div>")
    elif rows:
        A("<p class='lede'>A log exists but the comparative analysis was unavailable.</p>")
    else:
        A("<p class='lede'>Not yet obtained.</p>"
          "<div class='note bad'>No loss curve, checkpoint or metric to report.</div>")
    A("</section>")

    # 7 --------------------------------------------------------- critique
    A("<section><h2><span class='n'>7</span>Critique of the process</h2>"
      "<p class='lede'>Written to be useful rather than reassuring. Severity reflects how much it "
      "would change a conclusion, not how hard it is to fix.</p>")
    crits = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                        "handoff", "crits.json")))
    sev = {"bad": ("t-bad", "would invalidate a conclusion"),
           "warn": ("t-warn", "limits interpretation"),
           "ok": ("t-pend", "missed opportunity")}
    for level, title, text, fix in crits:
        cls, lab = sev[level]
        A(f"<div class='crit'><div class='hd'><span>{html.escape(title)}</span>"
          f"<span class='tag {cls}'>{lab}</span></div>"
          f"<div class='bd'>{text}<div class='fix'><b>What would address it:</b> {fix}</div>"
          f"</div></div>")
    A("</section>")

    A("<section><h2><span class='n'}8</span>Reproducing this</h2>".replace("'}", "'>"))
    A("<p class='lede'>Every number above comes from a file in the repository or the data "
      "package; none is estimated.</p><table><tr><th>Claim</th><th>Source</th></tr>"
      "<tr><td>dataset and tier counts, split rules, curation, dropped records</td>"
      "<td><code>data/processed/README.md</code>, <code>splits_summary.txt</code></td></tr>"
      "<tr><td>architecture settings and parameter counts</td>"
      "<td>the config literal in <code>AtomFlow/app.py</code>; "
      "<code>sum(p.numel() for p in model.parameters())</code></td></tr>"
      "<tr><td>metal descriptor behaviour</td>"
      "<td><code>infrastructure/tests/test_metal_features.py</code></td></tr>"
      "<tr><td>zero-column surgery and parity</td>"
      "<td><code>infrastructure/tests/test_metal_surgery.py</code></td></tr>"
      "<tr><td>ligand fidelity loss behaviour</td>"
      "<td><code>infrastructure/tests/test_ligand_fidelity.py</code></td></tr>"
      "<tr><td>byte-identical parity designs</td>"
      "<td>md5 of generated PDBs, recorded per run manifest</td></tr></table>")
    A("<p>Training is launched with a single batch submission taking the item index, step count "
      "and overfit size; the run manifest records every loss weight, the ligand mode, the metal "
      "block dimension and the initial checkpoint, so a curve can never be read without knowing "
      "which terms produced it.</p></section>")

    A("</main><footer>Generated from committed repository code and the project data package. "
      "Sections marked &lsquo;not yet obtained&rsquo; are empty by choice: an absent result is "
      "reported as absent, never as an estimate.</footer>")

    doc = "\n".join(P)
    with open(out_path, "w") as fh:
        fh.write(doc)
    return out_path, len(rows)


if __name__ == "__main__":
    import sys
    log = sys.argv[1] if len(sys.argv) > 1 else None
    man = sys.argv[2] if len(sys.argv) > 2 else None
    p, n = build(log_path=log, manifest_path=man)
    print(f"wrote {p} ({os.path.getsize(p):,} bytes, {n} logged training steps)")

