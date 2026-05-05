#!/usr/bin/env python3
"""
vLLM-Omni CPU Wrapper

Forces vLLM to use CPU platform on Linux containers where automatic
detection fails (PyPI wheels don't have "cpu" in version string).

Usage: python vllm-cpu-wrapper.py serve <model> --omni [options]
"""
import sys

# Force CPU platform before vLLM imports it
import vllm.platforms
from vllm.platforms.cpu import CpuPlatform
vllm.platforms.current_platform = CpuPlatform()

# Now run the vLLM-Omni CLI (which extends base vLLM with --omni flag)
from vllm_omni.entrypoints.cli.main import main
sys.exit(main())
