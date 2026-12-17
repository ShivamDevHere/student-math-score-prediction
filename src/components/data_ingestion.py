import os
import sys

from src.logger import logging
from src.exception import CustomException
# from src.components.data-transformation import DataTransformation
from src.components.data_transformation import dataTransformation
from src.components.data_transformation import dataTansformationConfig
from src.components.model_trainer import modelTrainerConfig
from src.components.model_trainer import modelTrainer


import pandas as pd
from sklearn.model_selection import train_test_split
from dataclasses import dataclass

@dataclass
class DataIngestionConfig:
    train_data_path: str=os.path.join('artifacts', 'train.csv')
    test_data_path: str=os.path.join('artifacts', 'test.csv')
    raw_data_path: str=os.path.join('artifacts', 'data.csv')

class DataIngestion:
    def __init__(self):
        self.ingestion_cong = DataIngestionConfig()

    def initiate_data_ingestion(self):
        logging.info("Entered the data ingestion method or components")
        try:
            df = pd.read_csv('notebook/data/stud.csv')
            # df = pd.read_csv('notebookdata\stud.csv')
            logging.info("Reading Dataset and Dataframe")

            os.makedirs(os.path.dirname(self.ingestion_cong.train_data_path), exist_ok=True)

            df.to_csv(self.ingestion_cong.raw_data_path, index=False, header=True)

            logging.info("Train Test Split")

            train_set, test_set = train_test_split(df, test_size=0.2, random_state=42)

            train_set.to_csv(self.ingestion_cong.train_data_path, index=False, header=True)
            test_set.to_csv(self.ingestion_cong.test_data_path, index=False, header=True)

            logging.info("Data Ingestion Completed Successfully")

            return(
                self.ingestion_cong.train_data_path,
                self.ingestion_cong.test_data_path
            )

        except Exception as e:
            raise CustomException(e,sys)

if __name__=="__main__":
    obj=DataIngestion()
    train_data, test_data = obj.initiate_data_ingestion()

    data_transformation = dataTransformation()
    train_array,test_array, _= data_transformation.initialize_data_transformation(train_data, test_data)

    modeltrainer = modelTrainer()
    print(modeltrainer.initiate_model_training(train_array, test_array,))