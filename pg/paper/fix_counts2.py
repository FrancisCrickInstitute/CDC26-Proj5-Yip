#!/usr/bin/env python3
"""Finish the trainable-count correction in stage1_column_growth.py.

fix_counts.py handled ORGANOMETALLIC_PIPELINE.md but mis-detected this file as already
fixed: its "already fixed" guard tested the first line of the replacement, which is
identical to the first line of the original. Guard on the changed text instead.
"""
import pathlib, sys

p = pathlib.Path("/nemo/project/proj-datachallenge/2026/proj5-yip/pg/stage1_column_growth.py")
text = p.read_text()

OLD = ("The Stage 1 training loss is a single-batch value at batch size 1 and cannot resolve what\n"
       "86.7 K parameters are doing.")
NEW = ("The Stage 1 training loss is a single-batch value at batch size 1 and cannot resolve what\n"
       "10,752 masked parameters are doing (86,656 sit in the four widened tensors, but the\n"
       "gradient mask holds all but 10,752 of them bit-identical).")

if "10,752 masked parameters" in text:
    print("already fixed")
elif OLD in text:
    p.write_text(text.replace(OLD, NEW, 1))
    print("FIXED stage1_column_growth.py")
else:
    sys.exit("PATTERN NOT FOUND -- file changed since it was read")
