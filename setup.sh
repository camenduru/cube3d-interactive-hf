#!/bin/bash
git clone https://github.com/Roblox/cube.git
cd cube
pip install .[meshlab]

huggingface-cli download Roblox/cube3d-v0.1 --local-dir ./model_weights
