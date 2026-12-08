# Reciprocal rescaling check

Run `OPENBLAS_NUM_THREADS=1 python3 numerics/rescale.py` from the repository root with GCC and NumPy installed. The experiment fixes the signed random inputs at each size and varies an integer exponent from −16 through 16, using the exponents in the script. A is multiplied by 2 to that exponent and B by its reciprocal. The mathematical product stays constant. The output lists normalized maximum errors at exponents 0, 4, 8 and 16, followed by the maximum absolute error when A and B have disjoint support in the inner dimension.

The saved measurements used an Intel Core i7-9700F and GCC 13.3 with `-O3 -ffast-math -march=native`. The manifest fixes the accepted entries tested, independently of later leaderboard changes. [Recorded results](measured.json) · [Tested sources](entries.json) · [Test program](rescale.py)
