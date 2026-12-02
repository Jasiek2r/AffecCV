
class MapEmotions:
    def __init__(self):
        self.__keys = [
            "happiness",
            "surprise",
            "sadness",
            "anger",
            "fear",
            "disgust"
        ]
        self.__map = {self.__keys[i]: i for i in range(0, len(self.__keys))}

    def __getitem__(self, key):
        return self.__map[key]
    def count(self):
        return len(self.__keys)
