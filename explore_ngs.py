# %%
import pandas as pd
from flowcyt.utils import get_config


config = get_config()
metadata = pd.read_excel(config["META_PATH"])
# %%
metadata