"""tv2.run with the tailor_v15 patches loaded first. Same CLI as python -m tv2.run."""
import patches  # noqa: F401  (tailor_v15 options)
from tv2.run import main

if __name__ == "__main__":
    main()
