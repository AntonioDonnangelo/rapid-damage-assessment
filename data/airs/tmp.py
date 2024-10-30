import os
from glob import glob

blacks = [name for name in glob("train_raw/masks/*.tif") if '_vis' not in name]

print(blacks)

for file in blacks:
	os.remove(file)
	os.rename(file[:-4] + "_vis.tif", file)
