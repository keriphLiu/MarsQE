from utils import DiskIODataset,SEGDataset,REFDataset


class ImTrainingSet(DiskIODataset):
    def __init__(self, opts):
        opts['if_train'] = True
        super().__init__(**opts)


class ImTestSet(DiskIODataset):
    def __init__(self, opts):
        opts['if_train'] = False
        super().__init__(**opts)

class SEGTrainingSet(SEGDataset):
    def __init__(self, opts):
        opts['if_train'] = True
        super().__init__(**opts)


class SEGTestSet(SEGDataset):
    def __init__(self, opts):
        opts['if_train'] = False
        super().__init__(**opts)

class REFTrainingSet(REFDataset):
    def __init__(self, opts):
        opts['if_train'] = True
        super().__init__(**opts)


class REFTestSet(REFDataset):
    def __init__(self, opts):
        opts['if_train'] = False
        super().__init__(**opts)