"""Small explicit adapter to call after scoring the frozen held-out developer rows."""
from pathlib import Path
import numpy as np
import pandas as pd
from .metrics import check_probabilities

def write_developer_export(*,manifest, row_ids, targets, champion_pd, destination, challenger_pd=None):
    """Export actual probabilities; never derive or fabricate developer predictions here.

    row_ids are the original unique source IDs (or the exact generated ROW-* identifiers).
    The caller is responsible for fitting/tuning without using test rows.
    """
    frame=pd.DataFrame({"row_id":pd.Series(list(row_ids),dtype="string"),
                        "target":np.asarray(targets),
                        "champion_pd":check_probabilities(champion_pd)})
    if challenger_pd is not None: frame["challenger_pd"]=check_probabilities(challenger_pd)
    if frame.row_id.isna().any() or frame.row_id.duplicated().any():raise ValueError("Missing or duplicate row IDs.")
    frozen=pd.read_csv(manifest,dtype={"row_id":"string"})
    frozen=frozen[frozen.split=="test"].set_index("row_id")
    if set(frame.row_id)!=set(frozen.index):raise ValueError("Export IDs do not exactly match frozen test IDs.")
    if not np.array_equal(frame.target.to_numpy(),frozen.loc[frame.row_id.to_list(),"target"].to_numpy()):
        raise ValueError("Target mismatch.")
    path=Path(destination)
    if path.exists():raise FileExistsError(f"Refusing to replace {path}")
    path.parent.mkdir(parents=True,exist_ok=True)
    frame.to_csv(path,index=False)
    return path
