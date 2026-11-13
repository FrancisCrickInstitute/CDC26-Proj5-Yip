# CDC26 Project 5 — AtomFlow for metal-containing ligands

Handover pack. Everything here was measured by code in the repo; no number is quoted from
memory. Where a claim was later retracted, the retraction is kept rather than deleted.

**Repo:** `FrancisCrickInstitute/CDC26-Proj5-Yip`, branch `ruan-infrastructure`
(infrastructure under `infrastructure/`). Latest relevant commit: `4370fcb`.

---

## Start here

| File | What it is | Read it if |
|---|---|---|
| [METHODS.md]({{artifact:451d2ed9-a6bf-47e1-88bb-fd793db5a37b}}) | Every term defined in plain language — what "rebalanced" means, exactly what MSE computes, how the coordination term works, what each structural check measures, and the side-chain limitation | You want to understand or check any number |
| [RESULTS.md]({{artifact:73074523-6b8a-45d1-b88d-ce2adec206f3}}) | All measured results, including the one we retracted and why | You want the findings |
| [metal_deck.html]({{artifact:41ff1da9-5513-4ad9-8ddc-a4208196c30d}}) | 13-slide presentation, self-contained — no network, no dependencies. Open in any browser; arrow keys or click, F for fullscreen | You are presenting |
| [SPEAKER_SCRIPT.md]({{artifact:f9b1d0cc-3ae6-42aa-9081-2d110863dea0}}) | What to say per slide, plus anticipated questions with answers | You are presenting |

---

## The one-paragraph summary

Stock AtomFlow cannot tell one metal from another — Zn²⁺, Mg²⁺ and Ca²⁺ are bit-identical to
it. We added an 18-dimension metal descriptor, wrote the training loop (the released code
ships none), and added a term that asks the protein to grip the metal. **On held-out sites
the result reproduces metal-containing ligands substantially better than stock** — ligand
shape error −58%, bond error −45%, clashes −65%. **It is worse at placing the backbone
relative to the metal**: it crowds the iron at 2.14–3.71 Å where a real haem protein holds the
backbone 5.68–6.86 Å away. Metal binding is **not** solved.

---

## Structures — open these in PyMOL, ChimeraX or Mol*

All four are the same haem (43 atoms) with a 151-residue protein, so they overlay directly.

| File | What it is |
|---|---|
| [myoglobin_1a6m.pdb]({{artifact:3a3b95ce-0479-4f65-9f6c-68d11f1e5bed}}) | **Real** sperm-whale myoglobin, PDB 1A6M — the reference. His93 NE2 coordinates the iron at 2.06 Å |
| [myo_stock.pdb]({{artifact:aaa14e3e-0601-48ae-89b8-1dff7a15bf61}}) | Stock AtomFlow, unmodified |
| [myo_balanced.pdb]({{artifact:49a6a642-f83e-4cc9-a55f-fc726baed190}}) | Ours, rebalanced weights |
| [myo_band.pdb]({{artifact:bec05a0b-b220-42f0-9cac-b0ff228bad9a}}) | Ours, rebalanced + two-sided band + per-ligand targets |
| [hem_input.sdf]({{artifact:0d1e7409-5e89-4db1-8ec2-927e7aeeefc6}}) | The haem that was fed in, for comparing what came out |

**What to look at first:** load the real one and ours together and look at the iron. Ours sits
too close to the backbone. That is the headline limitation, and it is visible by eye.

---

## Figures

Five turntable animations, all 36 frames, all usable directly in slides. Each is a rotating
3D view; the ligand is drawn as coloured atoms (orange iron, blue nitrogen, red oxygen) and
the protein as a pale Cα trace.

| Figure | Shows | Caution |
|---|---|---|
| [anim_myoglobin.gif]({{artifact:3ea99b15-adf9-414a-b727-5deea1ee5d09}}) | **The headline comparison.** Real myoglobin, stock AtomFlow and our rebalanced model, all 151 residues, one common scale centred on the haem | — |
| [myoglobin_vs_stock.gif]({{artifact:c4d23353-a7cc-44c1-8f41-936f62467b5d}}) | **Pairwise.** Real myoglobin beside stock AtomFlow alone | — |
| [myoglobin_vs_ours.gif]({{artifact:dfd7f790-6340-47dc-b711-f8f3ee1a6cdf}}) | **Pairwise.** Real myoglobin beside our rebalanced model alone | The 3.63 Å caption is labelled *too close* on the figure itself — do not read it as an improvement |
| [anim_native.gif]({{artifact:e2abb356-3e95-4fcf-9f0c-aee13ecdc3c6}}) | **The problem, stated.** The real haem we asked for (flat ring, Fe–N 2.06 Å) beside what stock AtomFlow built (Fe–N 2.55–3.06 Å, 7.7 Å RMSD) | — |
| [anim_collapse.gif]({{artifact:21a58151-42dc-48fa-a36b-d067d7942938}}) | **The failure.** Before and after the first training run: radius 16.0 → 5.3 Å, backbone spacing 3.85 → 1.65 Å, which is physically impossible | — |
| [anim_balanced.gif]({{artifact:c6935808-7d82-4251-a80e-8d75dd63ae02}}) | Stock AtomFlow beside the rebalanced model at 120 residues, labelled with nearest-donor distance and radius | **Do not present as a win.** The right-hand panel's 3.41 Å is *too close*, not better — a real haem protein holds the backbone 6–7 Å away. This figure was built for a claim we retracted (`RESULTS.md` §4). Use it to show the backbone recovering, not the metal distance |
| [anim_compare.gif]({{artifact:d51456ac-1144-4e08-9c33-a7254726f055}}) | Co-generating the cofactor vs holding it rigid: molecule 7.7 Å off → exact, protein contacts 1 → 5 | **Partly a tautology.** "Molecule exact (0.0 Å)" is guaranteed when the ligand is held fixed — it is not a model result. The contact count is the only informative number, and that run still left the nearest donor 6.74 Å away |

---

## Raw measurements

[measurements_myoglobin.json]({{artifact:c34a8960-169c-4dc1-af35-f9d88693a199}}) —
every number in `RESULTS.md` §6, at 151 residues.
[measurements_L120.json]({{artifact:b15f3d29-c0fe-4e3c-b69b-1f7f2659ac4a}}) —
the 120-residue comparison including the collapsed checkpoint.

---

## If you are picking this up

The blocker is in `RESULTS.md` §7: the coordination band works during training but not at
free generation, because the whole chain comes out too compact (radius 12.6 Å vs a real
15.0 Å). That is the clash term's job. Two concrete things to try, in order:

1. **Exempt bonded atom pairs from the clash term.** It currently penalises atoms for being
   chemically bonded, which wastes its capacity — and the clash term is the one that has to
   win. Known contributor: intra-ligand bonded pairs got worse for organics (HEM 98.26 →
   110.51).
2. **Install LigandMPNN** and close the loop: backbone → sequence with metal context → side
   chains → measure a real Fe–NE2 distance instead of a Cβ proxy. Nothing we can measure
   today is a true coordination distance, because the model places no side chains. It is not
   installed anywhere in the project (checked the tree, `pg/` and the venv).

**And the rule that cost us a day:** always generate a structure before believing a training
curve. One checkpoint had every curve improving while it was learning to collapse.

