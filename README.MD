 # 1. Create the local environment with Python 3.10 (most stable for YOLO)
conda create --prefix ./.venv python=3.10 -y

# 2. Activate the environment
# Note: You might need to type the full path if this doesn't work, but try this first:
conda activate ./.venv

# If the above fails, try: source activate ./.venv  OR  conda activate ./venv