from segmentation_models_pytorch.losses import JaccardLoss, DiceLoss

BINARY_LOSSES = {
    'jaccard': JaccardLoss('binary'),
    'dice': DiceLoss('binary')
    }

MULTILABEL_LOSSES = {
    'jaccard': JaccardLoss('multilabel'),
    'dice': DiceLoss('multilabel')
    }