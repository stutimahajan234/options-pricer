import os

# Must be set before numba is first imported. Allows the thread-count
# independence test to run even on single-core machines.
os.environ.setdefault("NUMBA_NUM_THREADS", "4")
