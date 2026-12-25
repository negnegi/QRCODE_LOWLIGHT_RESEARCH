# Six-reader run on Datasets B and D

Per-image results (`cascade_results.csv`) and the printed summary (`cascade_output.txt`) of the run reported in Tables 8 and 9 of the paper. Laptop: Intel Core i7-7500U, Windows 10, OpenCV 4.13.0, Python 3.10.11. The run was made with an earlier name of `src/evaluate_cascade.py`, in which the cascade was called `hybrid`; the column `hybrid` is the cascade.

Outcome codes: `correct`, `charset` (payload read, Shift-JIS text returned with the wrong character set; not counted as correct), `wrong`, `miss`, `enc_error` (decoder raised an error; counted as a miss).
