"""
Main entry point for the Stock Prediction Pipeline.

To run the Streamlit app:
    streamlit run Home.py

Or:
    streamlit run main.py
"""

import subprocess
import sys

if __name__ == "__main__":
    # Run the root-level Home.py which will discover pages/ directory
    subprocess.run([sys.executable, "-m", "streamlit", "run", "Home.py"])

