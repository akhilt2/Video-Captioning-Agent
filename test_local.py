#!/usr/bin/env python3
"""Local test script - runs agent with example tasks"""
import os
import sys

os.environ["INPUT_PATH"] = os.path.join(os.path.dirname(__file__), "examples", "tasks.json")
os.environ["OUTPUT_PATH"] = os.path.join(os.path.dirname(__file__), "output", "results.json")
os.environ.setdefault("MAX_FRAMES", "6")
os.environ.setdefault("MAX_NEW_TOKENS", "512")

os.makedirs(os.path.join(os.path.dirname(__file__), "output"), exist_ok=True)

sys.path.insert(0, os.path.dirname(__file__))

from agent import main
main()
