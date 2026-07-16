import numpy as np

def get_predictions(model, dataset):
    # True labels
    y_true = np.concatenate([
        labels.numpy() for _, labels in dataset
    ])

    # Predicted labels
    y_pred_probs = model.predict(dataset, verbose=0)
    y_pred = np.argmax(y_pred_probs, axis=1)

    return y_true, y_pred