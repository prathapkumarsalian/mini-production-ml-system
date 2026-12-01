"""Alias entrypoint: python -m serving.predict_batch --input ... --output ..."""
import sys
from serving.app import main

if __name__ == "__main__":
    sys.exit(main())
