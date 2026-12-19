from torch.nn import CrossEntropyLoss


def CrossEntropy(y_pred, y_true):
    return CrossEntropyLoss()(y_pred, y_true)
