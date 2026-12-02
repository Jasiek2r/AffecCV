from core.ml.models.efficientnet_classifier import EfficientNetClassifier


class ModelProvider:
    @staticmethod
    def get_model(num_classes):
        return EfficientNetClassifier(num_classes=num_classes)