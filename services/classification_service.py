class ClassificationService:
    def __init__(self, engine, dataset_loader):
        self.engine = engine
        self.dataset_loader = dataset_loader

    def run(self, mode: str = "train"):
        print("Loading dataset")
        train_loader, val_loader, test_loader = self.dataset_loader.load(mode=mode)
        print("Dataset loaded")
        history = self.engine.train(train_loader, val_loader)
        test_metrics = self.engine.test(test_loader) if test_loader is not None else None
        return {
            "history": history,
            "test": test_metrics,
        }

    def evaluate(self):
        _, _, test_loader = self.dataset_loader.load(mode="test")
        return self.engine.test(test_loader)