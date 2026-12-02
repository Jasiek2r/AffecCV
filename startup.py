from core.ml.dataset_loader import DatasetLoader
from core.ml.ml_engine import MlEngine
from core.ml.model_provider import ModelProvider
from services.classification_service import ClassificationService
from utility.map_emotions import MapEmotions


class Startup:
    def __init__(self):
        # define global configuration parameters here
        self.num_classes = None
        self.batch_size = 4
        self.epochs = 12
        self.__entrypoint = None

    def configure(self):
        # configure the dependencies used by application here
        map_emotions = MapEmotions()
        self.num_classes = map_emotions.count()
        engine = MlEngine(
            epochs=self.epochs,
            num_classes=self.num_classes,
            batch_size=self.batch_size
        )
        loader = DatasetLoader()
        service = ClassificationService(
            engine=engine,
            dataset_loader=loader
        )
        self.__entrypoint = service

    def run(self):
        self.__entrypoint.run()

