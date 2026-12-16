import os
import sys
from dataclasses import dataclass

import pandas as pd
import numpy as np

from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

from src.logger import logging
from src.exception import CustomException

@dataclass
class dataTansformationConfig:
    preprocessor_obj_file_path=os.path.join('artifacts', 'preprocessor.pkl')

class dataTransformation:
    def __init__(self):
        self.data_transformation_config = dataTansformationConfig()



if __name__=="__main__":
    obj=dataTransformation()
    # obj.get_data_transformation()
