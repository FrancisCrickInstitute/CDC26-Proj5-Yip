#!/usr/bin/env python3
"""Correct the Stage 1 trainable-parameter count in the two places that overstate it.

86,656 is the total numel of the four tensors carrying requires_grad=True. The backward
hook zeroes every gradient column outside the new slice, so only 10,752 of those can ever
change -- and verify_only_new_columns_moved() asserts the other 75,904 stay bit-identical.
The run logs print the right number already:

    tensors with requires_grad: 4; params in them 86,656 / 5,736,024;
    EFFECTIVE trainable (masked columns only) 10,752 (0.187% of the model)

Arithmetic: 20*(256+128+128) + 4*128 = 10,240 + 512 = 10,752.
"""
import pathlib, sys

PG = pathlib.Path("/nemo/project/proj-datachallenge/2026/proj5-yip/pg")

EDITS = [
    (PG / "ORGANOMETALLIC_PIPELINE.md",
     "on the pair projection; **86.7 K trainable of 5.7 M parameters (1.5 %)**.",
     "on the pair projection. The four widened tensors hold 86,656 parameters in total, but the\n"
     "backward hook zeroes every gradient column outside the new slice, so the **effective\n"
     "trainable count is 10,752 of 5,736,024 (0.187 %)** -- 20*(256+128+128) + 4*128 -- and\n"
     "`verify_only_new_columns_moved()` asserts the other 75,904 stay bit-identical. Do not quote\n"
     "86.7 K / 1.5 % as the trainable count: that is tensor numel, not maskable parameters."),

    (PG / "stage1_column_growth.py",
     "The Stage 1 training loss is a single-batch value at batch size 1 and cannot resolve what\n"
     "86.7 K parameters are doing.",
     "The Stage 1 training loss is a single-batch value at batch size 1 and cannot resolve what\n"
     "10,752 masked parameters are doing (86,656 sit in the four widened tensors, but the\n"
     "gradient mask holds all but 10,752 of them bit-identical)."),
]

for path, old, new in EDITS:
    text = path.read_text()
    if new.split("\n")[0] in text:
        print("ALREADY FIXED  %s" % path.name)
        continue
    if old not in text:
        sys.exit("PATTERN NOT FOUND in %s:\n%r" % (path, old[:80]))
    path.write_text(text.replace(old, new, 1))
    print("FIXED  %s" % path.name)
print("done")
