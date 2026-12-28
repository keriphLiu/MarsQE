import net

from .base_marsqe import BaseMarsQEAlgorithm


class MarsQEAlgorithm(BaseMarsQEAlgorithm):
    def __init__(self, opts_dict, if_train, if_dist):
        super().__init__(opts_dict=opts_dict, model_cls=net.MarsQE, if_train=if_train, if_dist=if_dist)
