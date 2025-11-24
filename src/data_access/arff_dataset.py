from kedro.io import AbstractDataset
from scipy.io import arff
import pandas as pd
from pathlib import Path

class ARFFDataset(AbstractDataset):
    def __init__(self, folderpath: str):
        self.folderpath = Path(folderpath)

    def _load(self) -> dict[str, pd.DataFrame]:
        files = list(self.folderpath.glob("*.arff"))
        if not files:
            raise FileNotFoundError(f"No ARFF files found in {self.folderpath}")

        result = {}
        for file in files:
            data, meta = arff.loadarff(file)
            df = pd.DataFrame(data)
            result[file.name] = df

        return result  # <-- dict of DataFrames


    def _save(self, data):
        raise NotImplementedError("Saving ARFF files is not implemented")

    def _describe(self):
        return dict(folderpath=str(self.folderpath))

