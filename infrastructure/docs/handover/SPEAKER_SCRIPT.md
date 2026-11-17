# Speaker script — Metal-aware AtomFlow

Deck: `metal_deck.html` · 9 slides · arrow keys or click · **F** fullscreen
Target: **10–12 minutes**, ~70 s per slide. Timings assume you do not read the slide aloud.

---

## Slide 1 — Metals can't go in  *(~70 s)*

> "AtomFlow is a tool that designs a protein to grip a molecule you show it. You draw the
> molecule, it invents a protein that binds it. Our project asked a simple question: what
> happens if the molecule contains a metal?"
>
> "This matters because about a third of real proteins are built around a metal atom. Iron
> carries oxygen in your blood. Magnesium runs most of metabolism. Zinc holds protein folds
> in shape. So a tool that can't take a metal can't design most of the interesting proteins."
>
> "The answer was: it stops. And the reason is structural — the model identifies every atom
> by what it's bonded to. A lone zinc ion is bonded to nothing, so it arrives as a blank and
> crashes the pipeline."

**Land this line, it's the whole motivation:**
> "And where it didn't crash, zinc, magnesium and calcium were *bit-identical* to the model —
> literally the same numbers. No amount of training could ever have fixed that, because the
> difference wasn't in the input at all."

---

## Slide 2 — What we changed  *(~75 s)*

> "So two moves. First, stop the crash. Three small patches: give atoms with too few
> neighbours a fallback reference frame, accept the dative bonds that metals form, and relax
> the chemistry checks that reject metal complexes. That took eight bare ions, four cofactors
> like haem and B12, and three iron–sulfur clusters from crashing to running end to end."
>
> "Second — and this is the real work — make the metal *describable*. We added eighteen
> numbers per atom: its size, charge, how many partners it prefers, in what geometry, how
> tightly it holds them. Deliberately physical descriptors rather than a lookup list, so a
> metal we never trained on still gets a sensible description."

**If asked why not just a one-hot of elements:** a one-hot gives every unseen metal a zero
vector; physical descriptors place a new metal near chemically similar ones automatically.

> "We also added a pairwise channel, so the model can express 'this *particular* residue binds
> this *particular* metal' — which turns out to matter a lot, and I'll come back to it."

**The credibility line:**
> "All of it was grafted on with zero-valued weights, so the model reproduces its original
> output byte for byte until those weights are trained. We verified that on three ligands.
> Nothing we added broke anything that already worked."

---

## Slide 3 — What it does today  *(~70 s)*

*Let the animation run for a beat before talking.*

> "Left is real haem — the iron-containing molecule in your blood. Right is what the
> unmodified AtomFlow produced, inside the protein it designed."
>
> "The problem is that AtomFlow doesn't *place* the molecule you give it. It *redraws* it
> from scratch alongside the protein. And on a rigid cofactor like haem, it gets it badly
> wrong."

**Numbers — say two, not five:**
> "Bonds crushed to 0.6 ångström and stretched to 3.1, where the real range is 1.2 to 2.1.
> The flat core buckled tenfold. The whole molecule is 7.7 ångström away from correct."

> "For context: haem's shape is essentially fixed in nature. It doesn't have the freedom the
> model is using."

---

## Slide 4 — Our approach  *(~90 s — densest slide, don't read it all)*

> "Four things worth knowing."
>
> "**The model** is small — 5.7 million parameters. We did *not* retrain from scratch; there
> isn't enough metal data for that. We grafted onto the released weights and fine-tuned."
>
> "**The objective** is where the interesting change is. The shipped loss only asked: is the
> protein backbone in the right place. Nothing asked about the ligand at all. We added terms
> that compare the generated molecule to the input — bond lengths, all pairwise distances,
> ring flatness — plus a coordination term that pulls protein donors onto the metal."
>
> "**The data** — 400 metal sites, but only 60 independent sequence clusters, so we report
> over clusters, not rows. We kept only sites where the metal genuinely touches protein, and
> weighted each by one over its cluster size, because otherwise 57% of the data is haem and
> you just learn haem."

**The honesty beat — this usually earns more credit than the results:**
> "And we found three things wrong with our own setup. Our first training set leaked — six of
> eight items were test or excluded data. The cropping option for oversized proteins was dead
> code that would have truncated exactly the residues that bind the metal. And one geometry
> check was reporting a perfect zero because it was measuring nothing at all."

---

## Slide 5 — After our changes  *(~70 s)*

> "Same request, both panels are generated proteins binding haem. Left is the unmodified
> model. Right holds the real cofactor rigid and designs the protein around it."
>
> "The molecule is now exactly right — bond lengths, ring flatness, iron–nitrogen distances
> all match the real cofactor to zero. And the protein makes five times more contact with it."

**Say this before anyone asks — it's the intellectually honest point:**
> "Now, I want to be precise about what that is. This is a change of *question*, not a smarter
> model. Haem's shape is fixed in nature, so asking the model to invent it was the wrong
> question in the first place. A perfect score here is guaranteed by construction. What it
> buys us is that this entire failure mode disappears for every rigid cofactor — haem,
> chlorophyll, B12."

---

## Slide 6 — Measured comparison  *(~85 s — the core result)*

> "This is the part that's a real result. Two training runs, identical data, identical seed.
> The only difference is whether the coordination term is switched on."
>
> "With it on, the nearest protein donor moves from 2.98 to
> 1.40 ångström of the metal, and the number of donors within three
> ångström goes from 6.1 to 7.6. The protein is learning to
> close on the metal."

**Why the ablation is the point:**
> "The ablation is what makes that readable. Backbone error and ligand geometry are the *same*
> in both runs. So this can't be explained by 'more training helped everything'. It's the new
> term specifically — and it costs nothing elsewhere."

**Then immediately, don't wait to be challenged:**
> "Two honest limits. The coordination rule was aimed at the wrong distance, so it only applied
> to 11 of our 163 training sites. A protein token in this model sits
> at the C-beta position, and we measured its true distance to a bound metal at
> 4.75 ångström — but we aimed at 2.1, which
> is the donor *atom* distance, roughly half as far."
>
> "And clashes got worse in both runs. The clash term is losing to the others."

> ⚠️ **If someone spots two different fractions:** 11/163 counts
> **training sites**; 26/500 counts **training steps** — the same
> fact measured two ways, since a step samples a site. Quote the sites figure; it's the more
> natural unit. The slide says both and labels them.

---

## Slide 7 — We checked the actual output  *(~85 s — this is the most important slide)*

*Let the animation run. Don't rush this one.*

> "Those were training numbers. So we did the obvious next thing: we took the trained weights and
> generated an actual structure."
>
> "And the metal numbers looked great. Nearest protein donor went from 6.2 to 2.5 ångström —
> that's real coordination range. Donors within three ångström went from zero to five. The
> porphyrin ring even got flatter."

**Then the turn — pause before this:**
> "Then we looked at the protein. Consecutive backbone atoms are 1.65 ångström apart. The peptide
> bond fixes that distance at 3.8. That isn't a bad fold — it's an impossible one. The whole chain
> shrank from a 16 ångström radius to 5.3, with 534 pairs of distant residues sitting on top of
> each other."
>
> "The protein imploded. And that's exactly why the metal numbers looked good — when everything
> collapses onto everything, the nearest donor ends up close to the metal by accident. It isn't
> binding. We're not claiming it."

**The lesson, which is the real takeaway of the whole project:**
> "We only caught this because we generated a structure. Every training curve pointed the right
> way — coordination loss falling, nearest donor improving, backbone and ligand metrics identical
> to the ablation. The model was learning to cheat, and the metrics were happy."

**Cause, if asked:**
Nothing in the objective holds the backbone at its correct spacing. The clash term that should
prevent collapse was already losing during training — violation rose 22 → 28 in *both* runs — and
we added a coordination pull at weight 50 on top of it. The pull won.

---

## Slide 8 — What the tool does now  *(~65 s)*

> "Concretely, what can someone do with this today? Clone the repo, point it at a molecule file,
> and get back a designed protein plus a report scoring about thirty geometric checks — each with
> a plain-English explanation of what it measured and whether it passed."
>
> "You can also hold a rigid cofactor's shape exactly if you only want the pose, and you can
> build a leak-free training set and fine-tune on your own metal sites."

**Be equally clear about the limits — this is the slide people will act on:**
> "What it will *not* do yet is reliably put the metal in a real binding site. Use it to generate
> and measure, not to trust. It also won't take SMILES for a metal — that text format genuinely
> cannot express metal bonds — so metals go in as SDF or mol2 files. And the cluster settings are
> ours; you'd edit two lines."

---

## Slide 9 — Next steps  *(~70 s)*

> "Split into two columns deliberately."
>
> "Left is what we could fix with what we already have. Re-aim the coordination term — that's
> about thirty minutes and it should take us from 11 graded sites out of
> 163 to most of them. Mask bonded atoms out of the clash term, which is why
> clashes rose. Evaluate on held-out clusters — we have no held-out number at all yet, only
> training curves. And train the pairwise channel, which exists and is verified but has never
> been given a gradient."
>
> "Right is what we'd need that we don't have. More GPU time — we ran 500 steps in twelve
> minutes, the paper ran seventy thousand on ten cards. More non-haem metal data. An
> independent validator, because right now we score our own geometry against our own
> assumptions."

**The deepest limitation — worth saying out loud:**
> "And the one that's structural: the model only places the C-beta atom of each residue. Real
> metal coordination happens at atoms further out on the side chain that the model never
> represents at all. You can get the backbone into the right neighbourhood, but you can't
> place the bond itself. That's not a tuning problem."

**Close on the ladder:**
> "So: metals run — done. The model can tell metals apart — done. The protein moves toward the
> metal — demonstrated, and on this test it beats the model we started from. The metal site
> is correct — not claimed."

---

## Jargon blocks on the slides

Three slides carry a dashed **"Jargon, plainly"** box. Don't read them aloud — they're there so a
non-specialist in the room can self-serve while you keep talking.

- **Slide 2 — zero-initialised graft:** new inputs bolted on with zero weights, so the model
  reproduces its original answers exactly until trained.
- **Slide 4 — coordination term:** the only rule that scores whether the protein actually grips
  the metal; every other rule we added is blind to position by design.
- **Slide 6 — ablation:** the same experiment with one piece removed, which is what isolates
  cause from coincidence.

If you only have time to explain one, explain **ablation** on slide 6 — it's what makes the
headline result credible rather than anecdotal.

---

# Anticipated questions

**"Did you actually train anything, or just patch it?"**
Both. The released model ships inference-only — no training step, every loss weight zero,
data paths literally the string `'xxx'`. We wrote the training loop. Two 500-step runs
completed, twelve minutes each.

**"Why is the model so small?"**
Not our choice — 5.7 M parameters is what the authors released. It's small for a structure
model, which is part of why we grafted onto it rather than retraining.

**"How do you know the metal features actually reach the network?"**
Zinc's descriptor has ten non-zero fields and the parameter count rose by exactly 9,216. The
output stayed byte-identical, which is the point: the information is present and connected but
contributes nothing until trained. If the flag had done nothing, we'd see identical output
too — so we checked the descriptor is populated, not just that parity held.

**"Isn't holding the ligand rigid cheating?"**
It's a different question, and we say so on the slide. For a rigid cofactor it's the *correct*
question — haem's internal geometry doesn't vary. For a flexible ligand it would be wrong.

**"11 out of 163 sites is a very small sample."**
Agreed, and that's why we're not claiming a magnitude. What's demonstrated is the mechanism
and its direction, with an ablation controlling for 'training helps everything'. The
calibration fix is measured and one line; we ran out of GPU queue, not out of understanding.

**"Why did clashes get worse?"**
Because bonded atom pairs aren't excluded from the clash term, so it penalises atoms for being
chemically bonded. It got worse equally in both runs, so it's independent of our coordination
work. Known, unfixed.

**"What would convince you it works?"**
A held-out evaluation on clusters the model never saw, reproducing what we see on haem. The
calibration is now correct and the single-ligand result is in (3.41 Å nearest donor against
stock's 6.18 Å, backbone intact). The held-out number is the one piece still missing.

**"Can we use this?"**
Yes for running metals through the pipeline and measuring what comes out — that's committed
and tested. The rebalanced checkpoint is the one to use; it is better than stock on the one
ligand we have measured. Not yet for trusting the metal site it produces as correct chemistry.

---

## Numbers to have in your head

| | |
|---|---|
| Ions distinguishable | 5 → 7 distinct descriptions |
| Added parameters | +9,216 (node), pair branch untrained |
| Parity | byte-identical on OQO, ZN, HEM |
| Haem before | 7.7 Å off, bonds 0.60–3.06 Å |
| Haem after (rigid) | 0.000 Å, 5× protein contact |
| Nearest donor | 2.98 → 1.40 Å |
| Donors within 3 Å | 6.1 → 7.6 |
| Graded steps | 26/500 — the caveat |
| True Cβ–metal | 4.75 Å median (we aimed at 2.1) |
| Data | 400 sites, 60 clusters |

---

## Late-breaking result — read before presenting

The retrained checkpoint was generated and measured after the first version of this script. It
**collapses**, and slide 7 now covers it. Numbers:

| | baseline | retrained | correct |
|---|---|---|---|
| Consecutive Cα spacing | 3.85 Å | **1.65 Å** | 3.80 Å |
| Radius of gyration | 16.0 Å | **5.3 Å** | ~13–14 Å |
| Non-adjacent Cα pairs <3 Å | 0 | **534** | 0 |
| Protein–ligand pairs <2 Å | 0 | **423** | 0 |
| Nearest donor to Fe | 6.18 Å | 2.52 Å | ~2.1 Å |

**Do not present that run's coordination improvement as a result.** It is a consequence of the
collapse. The diagnosis was: the coordination pull was weighted 50 against a clash rule weighted 1
— fifty to one against the only thing holding the chain together.

## Slide 8 — the fix, and the first result that beats stock AtomFlow

Two changes, nothing else: the coordination target was re-aimed from 2.1 Å (a side-chain donor
distance) to 4.75 Å (the Cβ distance the model can actually represent, measured from ground
truth), and the weights were inverted — coordination 5, clash 50.

| | stock | collapsed | **rebalanced** | correct |
|---|---|---|---|---|
| Consecutive Cα spacing | 3.85 Å | 1.65 Å | **4.00 Å** | 3.80 Å |
| Radius of gyration | 16.0 Å | 5.3 Å | **12.1 Å** | ~13–14 Å |
| Non-adjacent Cα pairs <3 Å | 0 | 534 | **0** | 0 |
| Nearest donor to Fe | 6.18 Å | 2.52 Å | **3.41 Å** | ~2.1 Å |
| Nearest Cα to Fe | 5.64 Å | 2.20 Å | **4.21 Å** | ~4.75 Å |

**How to say it:**
> "This is the first version that is better than the model we started from. The backbone is
> intact — correct spacing, nothing overlapping — and the protein has still moved more than two
> ångström closer to the iron than stock AtomFlow managed. It landed almost exactly on the
> distance we trained it towards, which is what you want to see: it converged on the target
> rather than through it."

**The caveat, in the same breath:**
> "One ligand, one chain length, one seed. A real haem site puts a side-chain donor at 2.1 Å and
> we are at 3.4. This is a working signal, not a validated model."

Coverage also went from 11 of 163 sites graded to 455 of 500 training steps — 91% — and the
clash penalty fell during training (6.47 → 5.28) instead of rising, which it had done in every
previous run.

