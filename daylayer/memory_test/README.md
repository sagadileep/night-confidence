# Test of the temporary memory on PandaSet
`get.py` fetches labels, front-camera calibration and times only (about 120 MB). `memtest.py old test` is the first memory, `memtest.py new test` the improved one.
Settings were chosen on every second drive (`dev`) and then run once on the others (`test`). The first memory had been run on all 103 drives before the split,
so its overall weakness was known. People's positions are the labels plus simulated camera noise; no detector was run.
Data: PandaSet, Scale AI and Hesai, CC BY 4.0 plus dataset terms (unofficial copy at huggingface.co/datasets/georghess/pandaset).
